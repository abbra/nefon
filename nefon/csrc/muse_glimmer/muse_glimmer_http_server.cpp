#include "muse_glimmer_http_server.hpp"
#include "muse_draft_tree.hpp"
#include "orbital_memory.hpp"
#include "tool_schema_index.hpp"
#include "http_common.hpp"
#include "server_helpers.hpp"
#include "ngram_draft_matcher.hpp"
#include "web_tools.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <deque>
#include <filesystem>
#include <fstream>
#include <httplib.h>
#include <json.hpp>
#include <numeric>
#include <random>
#include <unordered_map>

namespace hf {
namespace muse_glimmer {

namespace {
using hf::http_common::valid_utf8_prefix_len;
using hf::http_common::format_sse_data;
using hf::http_common::format_anthropic_sse;
using hf::http_common::anthropic_to_oai_messages;

bool const_time_eq_str(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

// Locate the token index right after the first `<|eot|>` closing the system message
// (returns 0 if no system `<|eot|>` is found within the first 49,152 tokens).
template <typename TokT>
int find_muse_system_eot_pos(const TokT& tok, const std::vector<int64_t>& prompt_ids) {
    const int lim = std::min(static_cast<int>(prompt_ids.size()), 49152);
    const int64_t eot_id = tok.eot_token_id();
    if (eot_id >= 0) {
        for (int i = 0; i < lim; ++i) {
            if (prompt_ids[static_cast<size_t>(i)] == eot_id) {
                return i + 1;
            }
        }
    }
    return 0;
}

// Locate the token index right after the first user turn `<|eot|>` following `sys_end`.
template <typename TokT>
int find_muse_first_user_eot_pos(const TokT& tok, const std::vector<int64_t>& prompt_ids, int sys_end) {
    if (sys_end <= 0 || sys_end >= static_cast<int>(prompt_ids.size())) return 0;
    const int lim = std::min(static_cast<int>(prompt_ids.size()), sys_end + 4096);
    const int64_t eot_id = tok.eot_token_id();
    if (eot_id >= 0) {
        for (int i = sys_end; i < lim; ++i) {
            if (prompt_ids[static_cast<size_t>(i)] == eot_id) {
                return i + 1;
            }
        }
    }
    return 0;
}

// Pin Sub-band 1 `[0, pinned_len)` of the Fixed-Frame `[recalled]` band with:
//  (1) Native system-framed Muse-Glimmer tool schemas + `<atem:function_calls>` protocol, AND
//  (2) The initial user request for this session (capped at ~160 tokens)
// so neither declared tools nor the session's original goal are ever lost in `[gist]` compaction.
template <typename TokT>
int pin_fixed_frame_tool_schemas(
    MuseGlimmerEngine& engine,
    const TokT& tok,
    int slot,
    const std::vector<int64_t>& prompt_ids)
{
    if (!engine.fixed_frame_enabled()) return 0;
    const auto& cfg = engine.fixed_frame_config();
    if (cfg.recalled_cap < 128 || engine.slot_pos(slot) < cfg.recalled_start()) return 0;

    const int sys_end = find_muse_system_eot_pos(tok, prompt_ids);
    const int scan_end = (sys_end > 0) ? sys_end : std::min(static_cast<int>(prompt_ids.size()), 49152);
    if (scan_end <= 0) return 0;

    std::string sys_text;
    sys_text.reserve(static_cast<size_t>(scan_end) * 4);
    for (int i = 0; i < scan_end; ++i) {
        sys_text += tok.decode_one(prompt_ids[static_cast<size_t>(i)], false);
    }
    const auto schemas = hf::extract_tool_schemas_from_text(sys_text, sys_text.size());

    // Extract initial user request right after `sys_end` (up to ~640 chars) so the model always
    // retains the session's primary task even at 100K-2M tokens.
    std::string goal_block;
    if (sys_end > 0 && sys_end < static_cast<int>(prompt_ids.size())) {
        const int u_end = find_muse_first_user_eot_pos(tok, prompt_ids, sys_end);
        const int u_lim = (u_end > sys_end) ? std::min(u_end, sys_end + 256)
                                            : std::min(static_cast<int>(prompt_ids.size()), sys_end + 256);
        std::string utext;
        utext.reserve(static_cast<size_t>(std::max(0, u_lim - sys_end)) * 4);
        for (int i = sys_end; i < u_lim; ++i) {
            utext += tok.decode_one(prompt_ids[static_cast<size_t>(i)], false);
        }
        const size_t mp = utext.find("<|message|>");
        if (mp != std::string::npos) {
            utext.erase(0, mp + 11);
        }
        const size_t ep = utext.find("<|eot|>");
        if (ep != std::string::npos) {
            utext.erase(ep);
        }
        // Skip visual placeholders if Turn 1 started with raw image patches.
        if (utext.size() > 1024) utext.resize(1024);
        if (!utext.empty()) {
            goal_block = "<|start|>system<|message|>[Initial user request for this session]\n" + utext + "\n<|eot|>";
        }
    }

    const int max_pin_toks = std::min(std::max(160, (cfg.recalled_cap * 3) / 5), 1024);
    const int tool_budget_toks = goal_block.empty()
        ? max_pin_toks
        : std::max(128, max_pin_toks - 256);
    std::string combined;
    if (!schemas.empty()) {
        combined = hf::format_muse_glimmer_tool_recall_block(
            schemas, sys_text, static_cast<size_t>(tool_budget_toks) * 4);
    }
    if (!goal_block.empty()) {
        if (!combined.empty()) combined += '\n';
        combined += goal_block;
    }
    if (combined.empty()) return 0;

    std::vector<int64_t> pin_toks = tok.encode(combined, true);
    if (pin_toks.empty()) return 0;
    const int pin_len = std::min(static_cast<int>(pin_toks.size()), max_pin_toks);
    engine.rehydrate_fixed_frame_recalled(
        slot, pin_toks.data(), pin_len, /*recalled_offset=*/0, /*mask_unused_tail=*/true);
    return pin_len;
}

// Per-turn orbital span rehydration for opt-in Fixed-Frame Global KV mode.
// Delegates Sub-band 2 Orbital conversation recall to shared FixedFrameSlotController.
template <typename TokT>
void maybe_rehydrate_fixed_frame_slot(
    MuseGlimmerEngine& engine,
    const TokT& tok,
    int slot,
    const std::vector<int64_t>& prompt_ids,
    const std::vector<std::string>* bloom_boost_symbols = nullptr,
    hf::fixed_frame::FixedFrameSlotController* ctrl = nullptr)
{
    if (!engine.fixed_frame_enabled()) return;
    const auto& cfg = engine.fixed_frame_config();
    if (cfg.recalled_cap <= 0 || prompt_ids.size() <= static_cast<size_t>(cfg.frame_cap())) return;

    hf::fixed_frame::FixedFrameSlotController local_ctrl(
        slot + 1, hf::fixed_frame::FixedFrameChatFraming::muse_glimmer());
    auto& c = (ctrl != nullptr) ? *ctrl : local_ctrl;
    if (c.meta(slot).pinned_tool_len <= 0) {
        c.meta(slot).pinned_tool_len = pin_fixed_frame_tool_schemas(engine, tok, slot, prompt_ids);
    }
    const int sys_end = find_muse_system_eot_pos(tok, prompt_ids);
    c.rehydrate_cold(
        slot, cfg, prompt_ids, sys_end,
        [&](int64_t id) { return tok.decode_one(id, false); },
        [&](const std::string& s) { return tok.encode(s, true); },
        [&](int s, const int64_t* t, int n, int off, bool mask) {
            engine.rehydrate_fixed_frame_recalled(s, t, n, off, mask);
        },
        bloom_boost_symbols);
}

// Fast targeted warm-turn Bloom rehydration for fixed-frame mode via FixedFrameSlotController.
template <typename TokT>
bool maybe_rehydrate_fixed_frame_bloom_spans(
    MuseGlimmerEngine& engine,
    const TokT& tok,
    int slot,
    const std::vector<int64_t>& prompt_ids,
    size_t hit_lcp,
    const std::vector<std::string>& esc_syms,
    hf::fixed_frame::FixedFrameSlotController& ctrl,
    std::atomic<uint64_t>& fp_cnt)
{
    if (!engine.fixed_frame_enabled() || esc_syms.empty()) return false;
    const int sys_end = find_muse_system_eot_pos(tok, prompt_ids);
    return ctrl.rehydrate_warm_bloom(
        slot, engine.fixed_frame_config(), engine.slot_bloom_spill(slot),
        prompt_ids, sys_end, hit_lcp, esc_syms, fp_cnt,
        [&](int64_t id) { return tok.decode_one(id, false); },
        [&](const std::string& s) { return tok.encode(s, true); },
        [&](int s, const int64_t* t, int n, int off, bool mask) {
            engine.rehydrate_fixed_frame_recalled(s, t, n, off, mask);
        });
}

// Populate slot's O(1) whole-symbol Bloom spill filter from compressed/evicted ranges
// via shared FixedFrameSlotController::index_bloom_spill.
template <typename TokT>
void index_slot_bloom_spill(
    MuseGlimmerEngine& engine,
    const TokT& tok,
    int slot,
    const std::vector<int64_t>& prompt_ids)
{
    if (!engine.slot_has_compressed_spans(slot)) return;
    hf::fixed_frame::FixedFrameSlotController::index_bloom_spill(
        engine.slot_bloom_spill(slot), prompt_ids,
        [&](int64_t id) { return tok.decode_one(id, false); });
}

// Check Turn 2+ query suffix against a slot's evicted-symbol Bloom guard.
// Returns true iff a genuine compressed-symbol hit occurred and exact spans were found
// (filtering Bloom false positives against host prompt_ids at zero GPU cost).
template <typename TokT>
bool check_slot_bloom_spill_escalation(
    MuseGlimmerEngine& engine,
    const TokT& tok,
    int slot,
    const std::vector<int64_t>& prompt_ids,
    size_t hit_lcp,
    std::atomic<uint64_t>& probes_cnt,
    std::atomic<uint64_t>& hits_cnt,
    std::atomic<uint64_t>& fp_cnt,
    std::atomic<uint64_t>& esc_cnt,
    std::vector<std::pair<int, int>>& out_pin_spans,
    std::vector<std::string>& out_matched_syms)
{
    out_pin_spans.clear();
    out_matched_syms.clear();
    if (!hf::bloom_spill_guard_enabled() || hit_lcp == 0 || hit_lcp >= prompt_ids.size() ||
        !engine.slot_has_compressed_spans(slot)) {
        return false;
    }
    const size_t suffix_len = std::min<size_t>(512, prompt_ids.size() - hit_lcp);
    const size_t suffix_start = prompt_ids.size() - suffix_len;
    std::string qtext;
    qtext.reserve(suffix_len * 4);
    for (size_t i = suffix_start; i < prompt_ids.size(); ++i) {
        qtext += tok.decode_one(prompt_ids[i], false);
    }
    const auto qsyms = hf::extract_whole_symbols(qtext, 64);
    if (qsyms.empty()) return false;

    probes_cnt.fetch_add(1, std::memory_order_relaxed);
    const auto& bloom = engine.slot_bloom_spill(slot);
    const auto dec = bloom.evaluate(qsyms);
    if (!dec.should_escalate) return false;

    hits_cnt.fetch_add(1, std::memory_order_relaxed);
    out_matched_syms = dec.matched_symbols;

    if (engine.fixed_frame_enabled()) {
        esc_cnt.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // On PHOTON-DSA, re-prefilling a warm slot from scratch destroys multi-turn KV cache hit rates
    // whenever a follow-up mentions any previously seen identifier (e.g., `size_t`). Keep cold
    // exact-pinning re-prefill strictly opt-in via NEFON_BLOOM_SPILL_REPREFILL=1.
    static const bool allow_photon_reprefill = []() {
        const char* e = std::getenv("NEFON_BLOOM_SPILL_REPREFILL");
        return (e != nullptr && std::atoi(e) != 0);
    }();
    if (!allow_photon_reprefill) {
        return false;
    }

    auto spans = hf::verify_and_locate_compressed_symbol_spans(
        prompt_ids.data(),
        static_cast<int>(hit_lcp),
        [&](int64_t id) { return tok.decode_one(id, false); },
        bloom.compressed_ranges(),
        dec.matched_symbols,
        /*halo_tokens=*/96,
        /*max_total_tokens=*/2048);
    if (spans.empty()) {
        fp_cnt.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    esc_cnt.fetch_add(1, std::memory_order_relaxed);
    out_pin_spans = std::move(spans);
    std::fprintf(stderr,
        "[BloomSpill] slot=%d escalated %zu symbol(s) (first='%s', fill=%.1f%%) -> pinning %zu verbatim span(s)\n",
        slot, out_matched_syms.size(),
        out_matched_syms.empty() ? "" : out_matched_syms[0].c_str(),
        100.0 * static_cast<double>(dec.bloom_fill_ratio),
        out_pin_spans.size());
    return true;
}

std::string extract_req_api_key(const httplib::Request& req) {
    if (req.has_header("x-api-key")) return req.get_header_value("x-api-key");
    if (req.has_header("Authorization")) {
        std::string v = req.get_header_value("Authorization");
        if (v.rfind("Bearer ", 0) == 0) return v.substr(7);
        return v;
    }
    return {};
}

void parse_gen_params_common(const nlohmann::json& body, MuseGlimmerGenParams& params) {
    params.temperature       = body.value("temperature", 1.0f);
    params.top_p             = body.value("top_p", 0.95f);
    params.top_k             = body.value("top_k", 64);
    params.min_p             = body.value("min_p", 0.0f);
    params.repeat_penalty    = body.value("repeat_penalty", 1.0f);
    params.presence_penalty  = body.value("presence_penalty", 0.0f);
    params.frequency_penalty = body.value("frequency_penalty", 0.0f);
    if (body.contains("logprobs") && body["logprobs"].is_boolean()) {
        params.return_logprobs = body["logprobs"].get<bool>();
    } else if (body.contains("logprobs") && body["logprobs"].is_number_integer()) {
        params.return_logprobs = true;
        params.top_logprobs = std::clamp(body["logprobs"].get<int>(), 0, 20);
    }
    if (body.contains("top_logprobs") && body["top_logprobs"].is_number_integer()) {
        params.top_logprobs = std::clamp(body["top_logprobs"].get<int>(), 0, 20);
    }
    if (body.contains("response_format") && body["response_format"].is_object()) {
        const auto& rf = body["response_format"];
        params.response_format_type = rf.value("type", "");
        if (rf.contains("json_schema") && rf["json_schema"].is_object()) {
            params.response_format_schema = rf["json_schema"].dump();
        }
    }
}

int resolve_think_budget(const nlohmann::json& body, const ServerConfig& cfg, const std::string& effort, int max_tokens) {
    int tb = body.value("thinking_budget", body.value("think_budget", cfg.think_budget));
    if (tb <= 0 && cfg.think_budget_from_effort) {
        if (effort == "low") tb = std::max(64, std::min(256, max_tokens / 2));
        else if (effort == "medium") tb = std::max(128, std::min(1024, max_tokens / 2));
        else if (effort == "high") tb = std::min(4096, max_tokens);
    }
    if (tb < 0 && cfg.think_budget_ratio > 0.0f && max_tokens > 0) {
        tb = std::max(64, static_cast<int>(static_cast<float>(max_tokens) * cfg.think_budget_ratio));
    }
    return tb;
}

std::string apply_response_format_hint(std::string prompt, const MuseGlimmerGenParams& params) {
    if (params.response_format_type == "json_object") {
        prompt += "\nRespond strictly with a valid JSON object.";
    } else if (params.response_format_type == "json_schema" && !params.response_format_schema.empty()) {
        prompt += "\nRespond strictly with valid JSON matching this schema: " + params.response_format_schema;
    }
    return prompt;
}

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

bool is_no_thinking_effort(const std::string& effort) {
    std::string e = effort;
    for (char& c : e) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return (e == "none" || e == "off" || e == "0" || e == "disabled");
}

std::string resolve_reasoning_effort(const nlohmann::json& j) {
    if (j.contains("reasoning_effort") && j["reasoning_effort"].is_string()) {
        return j["reasoning_effort"].get<std::string>();
    }
    if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
        const auto& kw = j["chat_template_kwargs"];
        if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
            return kw["reasoning_effort"].get<std::string>();
        }
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean() && !kw["enable_thinking"].get<bool>()) {
            return "none";
        }
    }
    if (j.contains("enable_thinking") && j["enable_thinking"].is_boolean() && !j["enable_thinking"].get<bool>()) {
        return "none";
    }
    if (j.contains("thinking") && j["thinking"].is_object() &&
        j["thinking"].value("type", "") == "disabled") {
        return "none";
    }
    return "xhigh";
}

bool resolve_disable_thinking(const nlohmann::json& j, const std::string& effort) {
    if (j.contains("enable_thinking") && j["enable_thinking"].is_boolean() && !j["enable_thinking"].get<bool>()) {
        return true;
    }
    if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
        const auto& kw = j["chat_template_kwargs"];
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean() && !kw["enable_thinking"].get<bool>()) {
            return true;
        }
    }
    if (j.contains("thinking") && j["thinking"].is_object() &&
        j["thinking"].value("type", "") == "disabled") {
        return true;
    }
    return is_no_thinking_effort(effort);
}

std::vector<std::string> parse_stop_sequences(const nlohmann::json& j, const char* key) {
    std::vector<std::string> out;
    if (!j.contains(key)) return out;
    const auto& v = j[key];
    if (v.is_string()) {
        const auto s = v.get<std::string>();
        if (!s.empty()) out.push_back(s);
    } else if (v.is_array()) {
        for (const auto& item : v) {
            if (item.is_string()) {
                const auto s = item.get<std::string>();
                if (!s.empty()) out.push_back(s);
            }
        }
    }
    return out;
}

std::pair<uint64_t, uint64_t> fnv1a_128(std::string_view data, uint64_t salt) {
    uint64_t h1 = 0xcbf29ce484222325ULL ^ salt;
    uint64_t h2 = 0x84222325cbf29ce4ULL ^ (salt * 0x9E3779B97F4A7C15ULL);
    for (unsigned char c : data) {
        h1 ^= c;
        h1 *= 0x100000001b3ULL;
        h2 ^= static_cast<uint64_t>(c) + 0x9eU;
        h2 *= 0x9ddfea08eb382d69ULL;
    }
    h1 ^= h1 >> 33;
    h1 *= 0xff51afd7ed558ccdULL;
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 33;
    h2 *= 0xc4ceb9fe1a85ec53ULL;
    h2 ^= h2 >> 33;
    return {h1, h2};
}

int64_t make_visual_token_id(uint64_t h1, uint64_t h2, int patch_idx) {
    const uint64_t mix = h1 ^ (h2 * 0x9E3779B97F4A7C15ULL);
    const uint64_t hi = (0xC0000000ULL | ((mix >> 15) & 0x3FFFFFFFULL)) << 32;
    const uint64_t lo = 0x80000000ULL | ((mix & 0x7FFFULL) << 16) |
                        (static_cast<uint64_t>(patch_idx) & 0xFFFFULL);
    return static_cast<int64_t>(hi | lo);
}

std::string resolve_muse_visual_source(const nlohmann::json& part, VisualKind kind) {
    std::string src = resolve_visual_source(part, kind);
    if (!src.empty()) return src;
    const char* key = (kind == VisualKind::Image) ? "image_url" : "video_url";
    if (part.contains(key) && part[key].is_string()) {
        return part[key].get<std::string>();
    }
    if (part.contains("url") && part["url"].is_string()) {
        return part["url"].get<std::string>();
    }
    return {};
}

std::vector<VisualAttachment> extract_muse_visual_attachments(const nlohmann::json& messages) {
    std::vector<VisualAttachment> out;
    if (!messages.is_array()) return out;
    int msg_idx = 0;
    for (const auto& m : messages) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) {
            ++msg_idx;
            continue;
        }
        for (const auto& part : m["content"]) {
            if (!part.is_object()) continue;
            const std::string t = part.value("type", "");
            VisualKind kind;
            if (t == "image" || t == "input_image" || t == "image_url") {
                kind = VisualKind::Image;
            } else if (t == "video" || t == "input_video" || t == "video_url") {
                kind = VisualKind::Video;
            } else {
                continue;
            }
            const std::string src = resolve_muse_visual_source(part, kind);
            if (src.empty()) {
                throw VisualSourceError("image/video block is missing a valid source or URL",
                                        "empty visual source in message " + std::to_string(msg_idx));
            }
            VisualAttachment a;
            a.kind = kind;
            a.message_index = msg_idx;
            a.source = src;
            a.media_type = part.value("media_type", "");
            out.push_back(std::move(a));
        }
        ++msg_idx;
    }
    return out;
}

} // namespace

void MuseGlimmerHttpServer::prepare_multimodal_prompt(
    const nlohmann::json& messages,
    std::vector<int64_t>& prompt_ids,
    std::vector<VisualEmbedSpan>& out_spans)
{
    out_spans.clear();
    const auto attachments = extract_muse_visual_attachments(messages);
    if (attachments.empty()) return;

    if (!vision_ || !vision_->loaded()) {
        throw VisualSourceError(
            "Vision is not enabled on this server (no mmproj weights loaded or started with --no-vision).",
            "MuseGlimmerVisionTower not loaded");
    }
    if (cfg_.vision_max_attachments > 0 &&
        static_cast<int>(attachments.size()) > cfg_.vision_max_attachments) {
        throw VisualSourceError(
            "Too many image/video attachments in request (max " +
                std::to_string(cfg_.vision_max_attachments) + ").",
            "attachments=" + std::to_string(attachments.size()));
    }

    struct VisionInflightGuard {
        std::atomic<int>& cnt;
        std::atomic<int64_t>& start_ns;
        VisionInflightGuard(std::atomic<int>& c, std::atomic<int64_t>& s) : cnt(c), start_ns(s) {
            if (cnt.fetch_add(1, std::memory_order_acq_rel) == 0) {
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                start_ns.store(ns, std::memory_order_release);
            }
        }
        ~VisionInflightGuard() {
            if (cnt.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                start_ns.store(0, std::memory_order_release);
            }
        }
    } vision_guard(vision_inflight_, vision_start_ns_);

    auto lookup_tok = [&](const char* piece, int64_t fallback) -> int64_t {
        const auto v = tok_.encode(piece, true);
        return (v.size() == 1) ? v[0] : fallback;
    };
    const int64_t tok_img_start = lookup_tok("<|image_start|>", 200080);
    const int64_t tok_img_end   = lookup_tok("<|image_end|>",   200081);
    const int64_t tok_vid_start = lookup_tok("<|vid_start|>",   200082);
    const int64_t tok_vid_end   = lookup_tok("<|vid_end|>",     200083);
    const int64_t tok_vid_sep   = lookup_tok("<|vid_frame_separator|>", 200087);
    const int64_t tok_vid_pad   = lookup_tok("<|video|>",       200091);
    const int64_t tok_img_pad   = lookup_tok("<|patch|>",       200092);

    VideoDecodeOptions dopts;
    dopts.max_pixels = cfg_.vision_max_pixels;
    dopts.min_pixels = cfg_.vision_min_pixels;
    dopts.video_target_side = cfg_.vision_video_side;
    dopts.sample_fps = cfg_.vision_video_fps;
    dopts.sources.allow_data_uri = true;
    dopts.sources.allow_http = cfg_.vision_allow_http;
    dopts.sources.allow_local_file = cfg_.vision_allow_local_files;
    const VisualPreprocessConfig pcfg = vision_->preprocess_config();

    struct EncodedAttachment {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        VisualKind kind = VisualKind::Image;
        int num_groups = 1;
        int tokens_per_group = 0;
        std::vector<std::string> timestamps;
        std::shared_ptr<const std::vector<float>> embeds;
    };
    std::vector<EncodedAttachment> encoded;
    encoded.reserve(attachments.size());

    size_t max_cache_entries = 16;
    if (const char* ce = std::getenv("NEFON_VISION_CACHE_ENTRIES"); ce && ce[0] != '\0') {
        max_cache_entries = static_cast<size_t>(std::max(0, std::atoi(ce)));
    }
    constexpr size_t kMaxCacheBytes = 256ULL << 20;

    for (const auto& att : attachments) {
        const uint64_t cfg_salt =
            (static_cast<uint64_t>(att.kind == VisualKind::Video ? 1 : 0) << 56) ^
            (static_cast<uint64_t>(dopts.max_pixels) * 0x9E3779B97F4A7C15ULL) ^
            (static_cast<uint64_t>(dopts.min_pixels) * 0xBF58476D1CE4E5B9ULL) ^
            (static_cast<uint64_t>(dopts.video_target_side) << 16) ^
            static_cast<uint64_t>(std::llround(dopts.sample_fps * 1000.0));
        const auto [h1, h2] = fnv1a_128(att.source, cfg_salt);

        EncodedAttachment ea;
        ea.h1 = h1;
        ea.h2 = h2;
        ea.kind = att.kind;

        auto lookup_vision_cache = [&]() -> bool {
            if (max_cache_entries == 0) return false;
            std::lock_guard<std::mutex> lk(vision_cache_mtx_);
            for (auto& e : vision_cache_) {
                if (e.h1 == h1 && e.h2 == h2 && e.kind == att.kind) {
                    e.last_use = ++vision_cache_seq_;
                    ea.num_groups = e.num_groups;
                    ea.tokens_per_group = e.tokens_per_group;
                    ea.timestamps = e.timestamps;
                    ea.embeds = e.embeds;
                    return true;
                }
            }
            return false;
        };

        bool cache_hit = lookup_vision_cache();

        if (!cache_hit) {
            // Serialize cache-miss vision encoding and re-check vision_cache_ inside the lock so
            // concurrent requests or client retries with identical images never re-encode twice.
            std::lock_guard<std::mutex> enc_lk(vision_encode_mtx_);
            cache_hit = lookup_vision_cache();
            if (!cache_hit) {
            const std::string disk_dir = VisionDiskCache::resolve_dir();
            const uint64_t disk_budget = VisionDiskCache::max_bytes();
            const uint64_t model_fp = disk_dir.empty() ? 0ULL : VisionDiskCache::model_fingerprint(*vision_);
            const int H = vision_->config().out_hidden_size;

            VisionDiskCache::DiskEntry disk_hit;
            const auto td0 = std::chrono::steady_clock::now();
            if (!disk_dir.empty() && VisionDiskCache::load(disk_dir, model_fp, h1, h2, att.kind, H, disk_hit)) {
                const auto td1 = std::chrono::steady_clock::now();
                const double read_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                const int total_toks = (H > 0) ? static_cast<int>(disk_hit.embeds.size() / static_cast<size_t>(H)) : 0;
                ea.num_groups = disk_hit.num_groups;
                ea.tokens_per_group = disk_hit.tokens_per_group;
                ea.timestamps = std::move(disk_hit.timestamps);
                ea.embeds = std::make_shared<const std::vector<float>>(std::move(disk_hit.embeds));
                std::fprintf(stderr,
                    "[MuseGlimmerVision] %s disk-cache hit -> %d visual tok (read=%.1f ms)\n",
                    att.kind == VisualKind::Video ? "video" : "image", total_toks, read_ms);
            } else {
            const auto tv0 = std::chrono::steady_clock::now();
            VideoClip clip;
            clip.source = att.source;
            clip.kind = att.kind;
            if (att.kind == VisualKind::Image) {
                clip.frames.push_back(load_image(att.source, dopts, pcfg));
            } else {
                clip = decode_video(att.source, dopts, pcfg);
            }
            const auto tv1 = std::chrono::steady_clock::now();
            const PreprocessedClip pp = preprocess_clip(clip, pcfg);
            const bool is_vid = (att.kind == VisualKind::Video);
            std::vector<float> emb = vision_->embed(pp, is_vid);
            const auto tv2 = std::chrono::steady_clock::now();

            const int total_toks = (H > 0) ? static_cast<int>(emb.size() / static_cast<size_t>(H)) : 0;
            ea.num_groups = is_vid ? std::max(1, pp.temporal_patches) : 1;
            ea.tokens_per_group = (ea.num_groups > 0) ? (total_toks / ea.num_groups) : total_toks;
            if (is_vid) {
                const VisualTokenPlan plan = plan_visual_tokens(clip, pcfg);
                ea.timestamps = plan.timestamps;
            }
            if (!disk_dir.empty() && disk_budget > 0ULL) {
                VisionDiskCache::DiskEntry de;
                de.num_groups = ea.num_groups;
                de.tokens_per_group = ea.tokens_per_group;
                de.timestamps = ea.timestamps;
                de.embeds = emb;
                (void)VisionDiskCache::save(disk_dir, model_fp, h1, h2, att.kind, H, de, disk_budget);
            }
            ea.embeds = std::make_shared<const std::vector<float>>(std::move(emb));

            const double dec_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            const double vit_ms = std::chrono::duration<double, std::milli>(tv2 - tv1).count();
            std::fprintf(stderr,
                "[MuseGlimmerVision] %s %dx%d (T=%d, %s) -> %d visual tok (decode=%.1f ms, vit=%.1f ms)\n",
                is_vid ? "video" : "image", pp.width, pp.height, pp.temporal_patches,
                vision_->gpu_enabled() ? "gpu" : "cpu",
                total_toks, dec_ms, vit_ms);
            }

            if (max_cache_entries > 0) {
                std::lock_guard<std::mutex> lk(vision_cache_mtx_);
                VisionCacheEntry entry;
                entry.h1 = h1;
                entry.h2 = h2;
                entry.kind = att.kind;
                entry.num_groups = ea.num_groups;
                entry.tokens_per_group = ea.tokens_per_group;
                entry.timestamps = ea.timestamps;
                entry.embeds = ea.embeds;
                entry.last_use = ++vision_cache_seq_;
                vision_cache_.push_back(std::move(entry));

                auto total_bytes = [&]() {
                    size_t sum = 0;
                    for (const auto& e : vision_cache_) {
                        if (e.embeds) sum += e.embeds->size() * sizeof(float);
                    }
                    return sum;
                };
                while (vision_cache_.size() > max_cache_entries ||
                       (vision_cache_.size() > 1 && total_bytes() > kMaxCacheBytes)) {
                    auto oldest = std::min_element(
                        vision_cache_.begin(), vision_cache_.end(),
                        [](const VisionCacheEntry& a, const VisionCacheEntry& b) {
                            return a.last_use < b.last_use;
                        });
                    vision_cache_.erase(oldest);
                }
            }
            }
        }
        encoded.push_back(std::move(ea));
    }

    // Expand every <|patch|> / <|video|> placeholder in prompt_ids to the exact
    // Muse-Glimmer token sequence and record VisualEmbedSpan offsets.
    std::vector<int64_t> expanded;
    expanded.reserve(prompt_ids.size() + encoded.size() * 512);
    size_t att_idx = 0;
    for (int64_t tid : prompt_ids) {
        if (tid == tok_img_pad || tid == tok_vid_pad) {
            if (att_idx >= encoded.size()) {
                throw VisualSourceError("multimodal placeholder mismatch",
                                        "more visual placeholders in prompt than attachments");
            }
            const auto& ea = encoded[att_idx++];
            if (ea.kind == VisualKind::Image) {
                expanded.push_back(tok_img_start);
                VisualEmbedSpan sp;
                sp.token_offset = static_cast<int>(expanded.size());
                sp.num_tokens = ea.tokens_per_group;
                sp.embeds = ea.embeds;
                sp.row_offset = 0;
                for (int i = 0; i < ea.tokens_per_group; ++i) {
                    expanded.push_back(make_visual_token_id(ea.h1, ea.h2, i));
                }
                expanded.push_back(tok_img_end);
                out_spans.push_back(std::move(sp));
            } else {
                expanded.push_back(tok_vid_start);
                for (int g = 0; g < ea.num_groups; ++g) {
                    if (g < static_cast<int>(ea.timestamps.size()) && !ea.timestamps[static_cast<size_t>(g)].empty()) {
                        const auto ts_ids = tok_.encode(ea.timestamps[static_cast<size_t>(g)], false);
                        expanded.insert(expanded.end(), ts_ids.begin(), ts_ids.end());
                    }
                    VisualEmbedSpan sp;
                    sp.token_offset = static_cast<int>(expanded.size());
                    sp.num_tokens = ea.tokens_per_group;
                    sp.embeds = ea.embeds;
                    sp.row_offset = g * ea.tokens_per_group;
                    for (int i = 0; i < ea.tokens_per_group; ++i) {
                        expanded.push_back(make_visual_token_id(ea.h1, ea.h2, g * ea.tokens_per_group + i));
                    }
                    out_spans.push_back(std::move(sp));
                    expanded.push_back((g + 1 < ea.num_groups) ? tok_vid_sep : tok_vid_end);
                }
            }
        } else {
            expanded.push_back(tid);
        }
    }
    if (att_idx != encoded.size()) {
        throw VisualSourceError("multimodal placeholder mismatch",
                                "encoded " + std::to_string(encoded.size()) +
                                    " attachments but matched " + std::to_string(att_idx));
    }
    prompt_ids = std::move(expanded);
}

struct MuseGlimmerHttpServer::BatchRequest {
    uint64_t rid = 0;
    const std::vector<int64_t>* prompt_ids = nullptr;
    const std::vector<VisualEmbedSpan>* visual_spans = nullptr;
    const MuseGlimmerGenParams* params = nullptr;
    uint64_t rng_state = 1;
    std::function<bool(int64_t)> on_token;
    std::function<bool()> should_abort;
    std::string session_id = "default";
    MuseGlimmerGenResult res;
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
};

std::shared_ptr<const CorpusDraftIndex> build_workspace_draft_corpus(
    const std::string& path_spec,
    const MuseGlimmerTokenizer& tok)
{
    if (path_spec.empty()) return nullptr;
    namespace fs = std::filesystem;
    const auto t0 = std::chrono::steady_clock::now();
    size_t max_tokens = 2000000;
    if (const char* env_mt = std::getenv("NEFON_DRAFT_CORPUS_MAX_TOKENS"); env_mt && env_mt[0] != '\0') {
        const long long v = std::atoll(env_mt);
        if (v >= 1024) max_tokens = static_cast<size_t>(v);
    }
    constexpr size_t kMaxFileBytes = 256ULL * 1024ULL;
    auto is_skip_dir = [](const std::string& name) -> bool {
        return name == ".git" || name == "node_modules" || name == "__pycache__" ||
               name == "target" || name == "models" || name == ".cache" || name == ".venv" ||
               name == "venv" || name.rfind("build", 0) == 0 || name == "dist" || name == ".idea";
    };
    auto is_text_ext = [](const fs::path& p) -> bool {
        const std::string ext = p.extension().string();
        if (ext.empty()) {
            const std::string fn = p.filename().string();
            return fn == "Makefile" || fn == "CMakeLists.txt" || fn == "Dockerfile" || fn == "LICENSE";
        }
        static const char* const kExts[] = {
            ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".hip",
            ".py", ".rs", ".go", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".swift", ".rb",
            ".sh", ".bash", ".zsh", ".cmake", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
            ".md", ".txt", ".sql", ".html", ".css", ".xml", ".proto", ".jinja", ".sculta"
        };
        for (const char* e : kExts) {
            if (ext == e) return true;
        }
        return false;
    };

    auto idx = std::make_shared<CorpusDraftIndex>();
    auto ingest_file = [&](const fs::path& fp) {
        if (idx->num_tokens() >= max_tokens) return;
        std::error_code ec;
        const auto fsz = fs::file_size(fp, ec);
        if (ec || fsz < 16 || fsz > kMaxFileBytes) return;
        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs) return;
        std::string content(static_cast<size_t>(fsz), '\0');
        ifs.read(content.data(), static_cast<std::streamsize>(fsz));
        const size_t got = static_cast<size_t>(ifs.gcount());
        content.resize(got);
        if (content.find('\0') != std::string::npos) return; // skip binary
        std::vector<int64_t> ids = tok.encode(content, false);
        if (ids.size() >= 4) {
            if (idx->num_tokens() + ids.size() > max_tokens) {
                ids.resize(max_tokens - idx->num_tokens());
            }
            if (ids.size() >= 4) idx->add_tokens(ids.data(), ids.size());
        }
    };

    size_t pos = 0;
    while (pos <= path_spec.size()) {
        size_t comma = path_spec.find(',', pos);
        if (comma == std::string::npos) comma = path_spec.size();
        std::string item = path_spec.substr(pos, comma - pos);
        pos = comma + 1;
        while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
        while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
        if (item.empty()) continue;

        std::error_code ec;
        fs::path root(item);
        if (!fs::exists(root, ec)) continue;
        if (fs::is_regular_file(root, ec)) {
            ingest_file(root);
        } else if (fs::is_directory(root, ec)) {
            fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
            fs::recursive_directory_iterator end;
            for (; it != end && !ec && idx->num_tokens() < max_tokens; it.increment(ec)) {
                const auto& entry = *it;
                std::error_code e2;
                if (entry.is_directory(e2)) {
                    if (is_skip_dir(entry.path().filename().string())) {
                        it.disable_recursion_pending();
                    }
                    continue;
                }
                if (entry.is_regular_file(e2) && is_text_ext(entry.path())) {
                    ingest_file(entry.path());
                }
            }
        }
    }
    if (idx->empty()) return nullptr;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[MuseGlimmerHttpServer] Indexed draft corpus '%s' (%zu files, %zu tokens in %.1f ms)\n",
                 path_spec.c_str(), idx->num_files(), idx->num_tokens(), ms);
    return idx;
}

MuseGlimmerHttpServer::MuseGlimmerHttpServer(
    MuseGlimmerEngine& engine,
    const MuseGlimmerTokenizer& tokenizer,
    const ServerConfig& cfg,
    MuseGlimmerDFlash2* dflash,
    MuseGlimmerMtp1* mtp1,
    MuseGlimmerVisionTower* vision,
    MuseGlimmerEagle3* eagle3)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), dflash_(dflash), eagle3_(eagle3), mtp1_(mtp1), vision_(vision)
{
    svr_ = std::make_unique<httplib::Server>();
    std::string corpus_path = cfg_.draft_corpus_path;
    if (corpus_path.empty()) {
        if (const char* env_dc = std::getenv("NEFON_DRAFT_CORPUS"); env_dc && env_dc[0] != '\0') {
            corpus_path = env_dc;
        }
    }
    if (!corpus_path.empty()) {
        draft_corpus_ = build_workspace_draft_corpus(corpus_path, tok_);
        if (draft_corpus_) {
            solo_planner_.echo.set_corpus(draft_corpus_);
        }
    }
    if (engine_.max_batch_slots() > 1) {
        batch_thread_ = std::thread(&MuseGlimmerHttpServer::batch_loop, this);
    }
}

MuseGlimmerHttpServer::~MuseGlimmerHttpServer() {
    stop();
    if (batch_thread_.joinable()) {
        batch_thread_.join();
    }
}

void MuseGlimmerHttpServer::stop() {
    if (svr_) {
        svr_->stop();
    }
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        batch_stop_ = true;
    }
    batch_cv_.notify_all();
}

MuseGlimmerGenResult MuseGlimmerHttpServer::run_batched_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const MuseGlimmerGenParams& params,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    const std::function<bool()>& should_abort,
    const std::string& session_id,
    const std::vector<VisualEmbedSpan>& visual_spans)
{
    BatchRequest req;
    req.rid = rid;
    req.prompt_ids = &prompt_ids;
    req.visual_spans = visual_spans.empty() ? nullptr : &visual_spans;
    req.params = &params;
    req.rng_state = rng_state;
    req.on_token = on_token;
    req.should_abort = should_abort;
    req.session_id = session_id.empty() ? std::string("default") : session_id;
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        batch_queue_.push_back(&req);
        queue_depth_.store(batch_queue_.size(), std::memory_order_relaxed);
    }
    batch_cv_.notify_one();
    std::unique_lock<std::mutex> lk(req.mtx);
    req.cv.wait(lk, [&] { return req.done; });
    rng_state = req.rng_state;
    return std::move(req.res);
}

int32_t sample_topk_candidates(
    const int32_t* ids,
    const float* vals,
    int K,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state);

static std::vector<std::pair<int32_t, double>> build_topk_distribution(
    const int32_t* ids,
    const float* vals,
    int K,
    float temperature,
    float top_p,
    int top_k)
{
    std::vector<std::pair<int32_t, double>> out;
    if (K <= 0) return out;
    if (temperature <= 0.0f || K == 1) {
        out.emplace_back(ids[0], 1.0);
        return out;
    }
    const int n = std::min(64, (top_k > 0 && top_k < K) ? top_k : K);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double max_v = static_cast<double>(vals[0]);
    double probs[64];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp((static_cast<double>(vals[i]) - max_v) * inv_t);
        sum += probs[i];
    }
    if (sum <= 0.0) {
        out.emplace_back(ids[0], 1.0);
        return out;
    }
    const double inv_sum = 1.0 / sum;
    int eff = n;
    double csum = 0.0;
    for (int i = 0; i < n; ++i) {
        probs[i] *= inv_sum;
        csum += probs[i];
        if (top_p > 0.0f && top_p < 1.0f && csum >= static_cast<double>(top_p)) {
            eff = i + 1;
            break;
        }
    }
    const double renorm = (csum > 0.0) ? (1.0 / csum) : 1.0;
    out.reserve(static_cast<size_t>(eff));
    for (int i = 0; i < eff; ++i) {
        out.emplace_back(ids[i], probs[i] * renorm);
    }
    return out;
}

static std::pair<bool, int32_t> verify_topk_draft_token(
    const int32_t* ids,
    const float* vals,
    int K,
    float temperature,
    float top_p,
    int top_k,
    int64_t draft_tok,
    uint64_t& rng_state)
{
    if (K <= 0) return {false, 0};
    if (temperature <= 0.0f || K == 1) {
        return {ids[0] == draft_tok, ids[0]};
    }
    const int n = std::min(64, (top_k > 0 && top_k < K) ? top_k : K);
    const float inv_t = 1.0f / temperature;
    const float max_v = vals[0];
    float probs[64];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] = std::exp((vals[i] - max_v) * inv_t);
        sum += probs[i];
    }
    if (sum <= 0.0f) return {ids[0] == draft_tok, ids[0]};
    const float inv_sum = 1.0f / sum;
    int eff = n;
    float csum = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] *= inv_sum;
        csum += probs[i];
        if (top_p > 0.0f && top_p < 1.0f && csum >= top_p) {
            eff = i + 1;
            break;
        }
    }
    const float renorm = (csum > 0.0f) ? (1.0f / csum) : 1.0f;
    int draft_idx = -1;
    for (int i = 0; i < eff; ++i) {
        probs[i] *= renorm;
        if (ids[i] == draft_tok) draft_idx = i;
    }
    auto next_u = [&]() -> float {
        rng_state ^= rng_state >> 12;
        rng_state ^= rng_state << 25;
        rng_state ^= rng_state >> 27;
        const uint64_t r = rng_state * 0x2545F4914F6CDD1DULL;
        return float((r >> 40) & 0xFFFFFFULL) / float(1ULL << 24);
    };
    const float p_draft = (draft_idx >= 0) ? probs[draft_idx] : 0.0f;
    if (p_draft > 0.0f && next_u() < p_draft) {
        return {true, static_cast<int32_t>(draft_tok)};
    }
    if (draft_idx >= 0) probs[draft_idx] = 0.0f;
    float rsum = 0.0f;
    for (int i = 0; i < eff; ++i) rsum += probs[i];
    if (rsum <= 0.0f) return {false, ids[0]};
    float u = next_u() * rsum;
    for (int i = 0; i < eff; ++i) {
        u -= probs[i];
        if (u <= 0.0f) return {false, ids[i]};
    }
    return {false, ids[eff - 1]};
}

void MuseGlimmerHttpServer::batch_loop() {
    (void)cudaSetDevice(engine_.device_id());
    const int max_slots = engine_.max_batch_slots();
    const int vocab_size = engine_.config().vocab_size;
    int prefill_chunk_cap = 256;
    bool prefill_chunk_cap_explicit = false;
    if (const char* pc = std::getenv("NEFON_MUSE_BATCH_PREFILL_CHUNK"); pc && pc[0] != '\0') {
        prefill_chunk_cap = std::max(0, std::atoi(pc));
        prefill_chunk_cap_explicit = true;
    }
    int decode_burst_cap = 6;
    if (const char* db = std::getenv("NEFON_MUSE_BATCH_DECODE_BURST"); db && db[0] != '\0') {
        decode_burst_cap = std::clamp(std::atoi(db), 1, 32);
    }

    struct ActiveSlot {
        bool occupied = false;
        bool prefilling = false;
        BatchRequest* req = nullptr;
        size_t prefill_offset = 0;
        size_t prefill_aligned_ckpt = 0;
        size_t prefill_shared_ckpt = 0;
        size_t prefill_tap_start = 0;
        size_t prefill_rehydrate_at = 0;
        double prefill_ms_acc = 0.0;
        int64_t next_tok = 0;
        int limit = 0;
        bool think_budget_hit = false;
        std::string generated_text;
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_decode_start;
        std::chrono::steady_clock::time_point last_used_tp;
        uint64_t last_used_seq = 0;
        NgramDraftMatcher ngram;
        MuseDraftPlanner planner;
        uint64_t planner_rid = 0;
        int mtp_hidden_row = -1;
        double df2_ema_acc = 2.5;
        int df2_last_acc = 0;
        bool adaptive_b16 = true;
    };
    std::vector<ActiveSlot> slots(static_cast<size_t>(max_slots));
    if (draft_corpus_) {
        for (auto& sl : slots) sl.planner.echo.set_corpus(draft_corpus_);
    }
    std::vector<float> logits_single(static_cast<size_t>(vocab_size));
    std::vector<float> logits_batch(static_cast<size_t>(max_slots) * static_cast<size_t>(vocab_size));
    std::vector<int32_t> batch_topk_ids(32ULL * 64ULL);
    std::vector<float> batch_topk_vals(32ULL * 64ULL);
    const bool allow_batch_topk64 = (std::getenv("NEFON_NO_BATCH_TOPK64") == nullptr);
    const bool allow_batch_spec = (std::getenv("NEFON_NO_BATCH_SPEC") == nullptr);
    const bool allow_elastic = (std::getenv("NEFON_NO_ELASTIC_BATCH") == nullptr);
    const bool use_df2_ngram = (std::getenv("NEFON_NO_DF2_NGRAM") == nullptr);
    const bool use_df2_tree = (std::getenv("NEFON_NO_DF2_TREE") == nullptr);
    const bool use_df2_dyn_tree = (std::getenv("NEFON_DF2_NO_DYN_TREE") == nullptr);
    int transient_ttl_s = 30;
    if (const char* ttl = std::getenv("NEFON_MUSE_TRANSIENT_TTL_S"); ttl && ttl[0] != '\0') {
        transient_ttl_s = std::max(0, std::atoi(ttl));
    }
    int slot0_pin_ttl_s = 300;
    if (const char* ttl0 = std::getenv("NEFON_MUSE_SLOT0_PIN_TTL_S"); ttl0 && ttl0[0] != '\0') {
        slot0_pin_ttl_s = std::max(0, std::atoi(ttl0));
    }
    int idle_spill_s = 30;
    if (const char* is = std::getenv("NEFON_MUSE_IDLE_SPILL_S"); is && is[0] != '\0') {
        idle_spill_s = std::max(0, std::atoi(is));
    }
    int idle_spill_delta = 2048;
    if (const char* id = std::getenv("NEFON_MUSE_IDLE_SPILL_DELTA"); id && id[0] != '\0') {
        idle_spill_delta = std::max(256, std::atoi(id));
    }
    std::vector<int> slot_last_spilled_pos(static_cast<size_t>(max_slots), 0);
    std::vector<uint64_t> slot_last_spilled_seq(static_cast<size_t>(max_slots), 0);
    const bool has_df2_global = (dflash_ != nullptr && dflash_->is_initialized());
    const int df2_max_slots = has_df2_global ? dflash_->max_slots() : 0;
    std::vector<bool> slot_df2_synced(static_cast<size_t>(max_slots), false);
    hf::fixed_frame::FixedFrameSlotController ff_ctrl(
        max_slots, hf::fixed_frame::FixedFrameChatFraming::muse_glimmer());
    auto update_slot_known_files = [&](int s, const std::vector<int64_t>& prompt_ids, int sys_end, int scan_until) {
        ff_ctrl.update_known_files(s, prompt_ids, sys_end, scan_until,
                                   [&](int64_t id) { return tok_.decode_one(id, false); });
    };
    auto reset_slot_ff_meta = [&](int s) {
        ff_ctrl.reset_slot(s);
    };
    auto can_df2_slot = [&](int s) -> bool {
        return has_df2_global && allow_elastic && s >= 0 && s < df2_max_slots;
    };
    auto df2_pos_of = [&](int s) -> int {
        return engine_.fixed_frame_enabled()
            ? static_cast<int>(engine_.slot_logical_pos(s))
            : engine_.slot_pos(s);
    };
    uint64_t idle_seq = 0;
    std::string last_published_sid;

    // Publish live engine status (busy/phase/tokens/session) as one consistent snapshot under
    // stats_mtx_ so /api/stats never mixes elapsed time and token counts across concurrent slots.
    auto refresh_live_telemetry = [&]() {
        int lead_s = -1;
        for (int s = 0; s < max_slots; ++s) {
            const auto& sl = slots[static_cast<size_t>(s)];
            if (!sl.occupied || sl.req == nullptr) continue;
            if (lead_s < 0 || (!sl.prefilling && slots[static_cast<size_t>(lead_s)].prefilling)) {
                lead_s = s;
            }
        }
        if (lead_s < 0) {
            active_busy_.store(false, std::memory_order_relaxed);
            active_phase_.store(0, std::memory_order_relaxed);
            active_output_tokens_.store(0, std::memory_order_relaxed);
            active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
            std::lock_guard<std::mutex> slk(stats_mtx_);
            active_snap_.busy = false;
            active_snap_.phase = 0;
            active_snap_.output_tokens = 0;
            return;
        }
        const auto& ls = slots[static_cast<size_t>(lead_s)];
        const size_t lead_in  = ls.req->prompt_ids ? ls.req->prompt_ids->size() : 0;
        const size_t lead_hit = ls.req->res.prefix_hit;
        const size_t lead_out = ls.req->res.gen_ids.size();
        const int lead_phase  = ls.prefilling ? 1 : 2;
        const auto lead_start = ls.prefilling ? ls.t_start : ls.t_decode_start;
        active_req_id_.store(ls.req->rid, std::memory_order_relaxed);
        active_prompt_tokens_.store(lead_in, std::memory_order_relaxed);
        active_prefix_hit_.store(lead_hit, std::memory_order_relaxed);
        active_output_tokens_.store(lead_out, std::memory_order_relaxed);
        active_seq_len_.store(df2_pos_of(lead_s), std::memory_order_relaxed);
        active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
        active_phase_.store(lead_phase, std::memory_order_relaxed);
        active_busy_.store(true, std::memory_order_relaxed);
        last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> slk(stats_mtx_);
            active_snap_.busy = true;
            active_snap_.phase = lead_phase;
            active_snap_.req_id = ls.req->rid;
            active_snap_.prompt_tokens = lead_in;
            active_snap_.prefix_hit = lead_hit;
            active_snap_.output_tokens = lead_out;
            active_snap_.start = lead_start;
            active_snap_.session_id = ls.req->session_id;
            if (ls.req->session_id != last_published_sid) {
                last_published_sid = ls.req->session_id;
                active_session_id_ = last_published_sid;
            }
        }
    };

    auto stash_slot_with_df2 = [&](int s, uint64_t protect_snap_id, bool keep_df2_sync = false) {
        if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)]) {
            std::vector<uint8_t> df2_kv, df2_ckpt_kv;
            int df2_pos = 0, df2_ckpt_pos = 0;
            (void)dflash_->export_kv_snapshot_slot(s, df2_kv, df2_pos, df2_ckpt_kv, df2_ckpt_pos);
            (void)engine_.stash_slot_prefix(
                s,
                df2_kv.empty() ? nullptr : &df2_kv, df2_pos,
                df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv, df2_ckpt_pos,
                protect_snap_id);
            if (!keep_df2_sync) {
                slot_df2_synced[static_cast<size_t>(s)] = false;
            }
        } else {
            (void)engine_.stash_slot_prefix(s, nullptr, 0, nullptr, 0, protect_snap_id);
        }
        slot_last_spilled_pos[static_cast<size_t>(s)] = engine_.slot_pos(s);
        slot_last_spilled_seq[static_cast<size_t>(s)] = slots[static_cast<size_t>(s)].last_used_seq;
    };

    auto compute_lcp_for_slot = [&](int s, const std::vector<int64_t>& prompt_ids,
                                    size_t& out_raw_lcp, bool& out_swa_clamped) -> size_t {
        const auto& hist = engine_.slot_history(s);
        const int cpos = engine_.slot_pos(s);
        out_raw_lcp = 0;
        out_swa_clamped = false;
        if (hist.empty() || cpos <= 0 || prompt_ids.size() <= 1) return 0;
        size_t lcp = hf::compute_token_lcp(hist, prompt_ids);
        out_raw_lcp = lcp;
        if (lcp == prompt_ids.size() && lcp > 0) --lcp;
        // Ignore trivial chat-template boilerplate matches (< 128 tok, e.g. the 32-token
        // system header) so brand-new sessions always get a clean slot reset, cold PHOTON-DSA
        // fastpath, and initial fixed-frame rehydration instead of inheriting a stale slot.
        if (lcp < 128) return 0;
        const int ck_raw = engine_.slot_swa_ckpt_raw_pos(s);
        if (ck_raw > 0 && static_cast<int>(lcp) > ck_raw &&
            (static_cast<int>(hist.size()) - static_cast<int>(lcp)) > engine_.swa_slack()) {
            lcp = static_cast<size_t>(ck_raw);
            out_swa_clamped = true;
        }
        if (engine_.use_kvarn_global() && lcp > 0) {
            const int compressed_delta = static_cast<int>(hist.size()) - cpos;
            const int target_pos = static_cast<int>(lcp) - compressed_delta;
            if (target_pos <= 0) {
                lcp = 0;
            } else if ((target_pos & 127) != 0 && (cpos >> 7) != (target_pos >> 7)) {
                const int aligned_pos = target_pos & ~127;
                lcp = (aligned_pos > 0) ? static_cast<size_t>(aligned_pos + compressed_delta) : 0;
            }
        }
        if (lcp > 0 && !engine_.can_reuse_prefix_slot(s, static_cast<int>(lcp))) {
            return 0;
        }
        return lcp;
    };

    auto finish_slot = [&](int s, const std::string& reason, const std::string& stop_seq, bool aborted) {
        engine_.clear_slot_visual_spans(s);
        auto& as = slots[static_cast<size_t>(s)];
        const auto t_end = std::chrono::steady_clock::now();
        as.req->res.decode_ms = as.prefilling
            ? 0.0
            : std::chrono::duration<double, std::milli>(t_end - as.t_decode_start).count();
        as.req->res.finish_reason = reason;
        as.req->res.matched_stop_sequence = stop_seq;
        as.req->res.aborted = aborted;
        const size_t in_tok = as.req->prompt_ids ? as.req->prompt_ids->size() : 0;
        const size_t hit_tok = as.req->res.prefix_hit;
        const size_t out_tok = as.req->res.gen_ids.size();
        const double pre_ms = as.req->res.prefill_ms;
        const double dec_ms = as.req->res.decode_ms;
        const uint64_t rid_done = as.req->rid;
        const std::string eff_sid = as.req->session_id.empty() ? std::string("default") : as.req->session_id;
        const std::string miss_reason = as.req->res.prefix_miss_reason;
        const uint64_t sp_steps = as.req->res.spec_steps;
        const uint64_t sp_acc = as.req->res.spec_accepted;

        total_prompt_tokens_ += in_tok;
        total_prefix_hit_tokens_ += hit_tok;
        total_gen_tokens_ += out_tok;
        total_spec_steps_ += sp_steps;
        total_spec_accepted_ += sp_acc;
        total_prefill_us_ += static_cast<uint64_t>(pre_ms * 1000.0);
        total_decode_us_ += static_cast<uint64_t>(dec_ms * 1000.0);
        last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
        {
            const double up_s = std::chrono::duration<double>(t_end - start_time_).count();
            const uint64_t min_idx = static_cast<uint64_t>(std::max(0.0, up_s) / 60.0);
            std::lock_guard<std::mutex> lk(stats_mtx_);
            RecentRecord rec;
            rec.id = rid_done;
            rec.uptime_s = up_s;
            rec.api = "oai";
            rec.session_id = eff_sid;
            rec.in_tokens = in_tok;
            rec.prefix_hit = hit_tok;
            rec.prefix_miss_reason = miss_reason;
            rec.out_tokens = out_tok;
            rec.prefill_ms = pre_ms;
            rec.decode_tps = (dec_ms > 0.0) ? (double(out_tok) * 1000.0 / dec_ms) : 0.0;
            rec.finish_reason = reason;
            last_prefix_miss_reason_ = miss_reason;
            const nlohmann::json ev = {
                {"rid", rid_done},
                {"in_tokens", rec.in_tokens},
                {"prefix_hit", rec.prefix_hit},
                {"miss_reason", rec.prefix_miss_reason},
                {"out_tokens", rec.out_tokens},
                {"prefill_ms", rec.prefill_ms},
                {"decode_tps", rec.decode_tps},
                {"finish_reason", rec.finish_reason}
            };
            log_ring_.push("request", ev);
            if (http_common::is_json_log_format()) {
                http_common::log_json_event("request", ev);
            }
            recent_records_.push_front(std::move(rec));
            if (recent_records_.size() > 64) recent_records_.pop_back();

            if (history_buckets_.empty() || history_buckets_.back().minute != min_idx) {
                LifetimeBucket b;
                b.minute = min_idx;
                history_buckets_.push_back(b);
                if (history_buckets_.size() > 120) history_buckets_.pop_front();
            }
            auto& cur_b = history_buckets_.back();
            cur_b.reqs += 1;
            cur_b.in_tokens += in_tok;
            cur_b.prefix_hit += hit_tok;
            cur_b.out_tokens += out_tok;
            cur_b.prefill_ms += pre_ms;
            cur_b.decode_ms += dec_ms;

            scale_stats_.record(in_tok, hit_tok, out_tok, pre_ms, dec_ms);

            auto& ss = session_stats_[eff_sid];
            ss.session_id = eff_sid;
            ss.requests += 1;
            ss.prompt_tokens += in_tok;
            ss.prefix_hit_tokens += hit_tok;
            ss.output_tokens += out_tok;
            ss.prefill_ms += pre_ms;
            ss.decode_ms += dec_ms;
            ss.spec_steps += sp_steps;
            ss.spec_accepted += sp_acc;
            ss.last_uptime_s = up_s;
            {
                const size_t npre = (in_tok > hit_tok) ? (in_tok - hit_tok) : 0;
                if (dec_ms > 0.1 && out_tok > 0) {
                    ss.decode_tps_samples.push_back(double(out_tok) * 1000.0 / dec_ms);
                    if (ss.decode_tps_samples.size() > 1024) ss.decode_tps_samples.pop_front();
                }
                if (pre_ms > 0.1 && npre > 0) {
                    ss.prefill_tps_samples.push_back(double(npre) * 1000.0 / pre_ms);
                    if (ss.prefill_tps_samples.size() > 1024) ss.prefill_tps_samples.pop_front();
                }
                if (pre_ms > 0.0) {
                    ss.prefill_ms_samples.push_back(pre_ms);
                    if (ss.prefill_ms_samples.size() > 1024) ss.prefill_ms_samples.pop_front();
                }
            }
        }
        if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)] && !as.prefilling && engine_.slot_pos(s) > 0) {
            dflash_->save_checkpoint_slot(s, df2_pos_of(s));
        } else if (can_df2_slot(s) && as.prefilling) {
            slot_df2_synced[static_cast<size_t>(s)] = false;
        }
        {
            std::lock_guard<std::mutex> lk(as.req->mtx);
            as.req->done = true;
        }
        as.req->cv.notify_one();
        as.occupied = false;
        as.prefilling = false;
        as.req = nullptr;
        as.prefill_offset = 0;
        as.prefill_aligned_ckpt = 0;
        as.prefill_shared_ckpt = 0;
        as.prefill_tap_start = 0;
        as.prefill_rehydrate_at = 0;
        as.prefill_ms_acc = 0.0;
        as.think_budget_hit = false;
        as.generated_text.clear();
        as.mtp_hidden_row = -1;
        as.last_used_seq = ++idle_seq;
        as.last_used_tp = t_end;
        active_seq_len_.store(df2_pos_of(s), std::memory_order_relaxed);
        // Elastic KV page reclamation: transient small slots (s > 0) return their KV pages
        // immediately on finish when small (< 4K tok) or when free global pages dip below 20%.
        // Skip in fixed-frame mode: every slot owns its fixed dedicated slice (<= 4K) so
        // resetting frees zero VRAM and would destroy warm multi-session prefix caches.
        if (allow_elastic && !engine_.fixed_frame_enabled() && s > 0) {
            const int sp = engine_.slot_pos(s);
            const double free_ratio =
                double(engine_.free_global_pages()) / double(std::max(1, engine_.num_global_pages()));
            if (sp > 0 && (sp < 4096 || free_ratio < 0.20)) {
                if (sp >= 512) {
                    stash_slot_with_df2(s, 0);
                }
                engine_.reset_slot(s);
                if (can_df2_slot(s)) {
                    dflash_->reset_slot(s);
                    slot_df2_synced[static_cast<size_t>(s)] = false;
                }
            }
        }
        refresh_live_telemetry();
    };

    auto has_repeat_loop = [](const std::vector<int64_t>& ids) -> bool {
        return hf::has_token_repeat_loop(ids);
    };

    auto in_reasoning_channel = [](const ActiveSlot& as) -> bool {
        return !as.think_budget_hit &&
               as.generated_text.find("to=user<|message|>") == std::string::npos &&
               as.generated_text.find("<atem:function_calls>") == std::string::npos &&
               as.generated_text.find("<|call|>") == std::string::npos;
    };

    // Emit a single token for slot `s`, returning:
    //   0 = continue (caller sets as.next_tok = tok)
    //   1 = finished/aborted
    //   2 = think_budget/reasoning switch performed (as.next_tok already updated; do not overwrite)
    std::function<int(int, int64_t)> try_emit;
    auto trigger_think_switch = [&](int s) -> int {
        auto& as = slots[static_cast<size_t>(s)];
        as.think_budget_hit = true;
        const std::vector<int64_t> switch_ids =
            tok_.encode("<|eom|><|start|>assistant to=user<|message|>", true);
        if (switch_ids.empty() ||
            engine_.slot_pos(s) + static_cast<int>(switch_ids.size()) >= engine_.max_seq_len() ||
            static_cast<int>(as.req->res.gen_ids.size()) >= as.limit) {
            finish_slot(s, "length", "", false);
            return 1;
        }
        for (int64_t st : switch_ids) {
            as.req->res.gen_ids.push_back(st);
            if (active_req_id_.load(std::memory_order_relaxed) == as.req->rid) {
                active_output_tokens_.store(as.req->res.gen_ids.size(), std::memory_order_relaxed);
            }
            as.generated_text += tok_.decode_one(st, false);
            if (as.req->on_token && !as.req->on_token(st)) {
                finish_slot(s, "abort", "", true);
                return 1;
            }
        }
        const auto& p = *as.req->params;
        const bool greedy = (p.temperature <= 0.0f);
        const bool want_taps = (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)]);
        int32_t tok = engine_.prefill_slot_chunk(
            s,
            switch_ids.data(),
            static_cast<int>(switch_ids.size()),
            /*compute_logits=*/true,
            greedy ? nullptr : logits_single.data(),
            want_taps ? dflash_->taps_buffer() : nullptr,
            want_taps
                ? std::function<void(int, int, const float*)>(
                      [&](int past_len, int chunk_len, const float* d_taps) {
                          dflash_->accept_context_slot(s, past_len, chunk_len, d_taps);
                      })
                : std::function<void(int, int, const float*)>{});
        if (!greedy) {
            tok = sample_logits(logits_single.data(), vocab_size,
                                p.temperature, p.top_p, p.top_k, as.req->rng_state,
                                p.min_p, p.repeat_penalty, p.presence_penalty, p.frequency_penalty,
                                &as.req->res.gen_ids);
        }
        as.mtp_hidden_row = -1;
        const int st = try_emit(s, tok);
        if (st == 0) {
            as.next_tok = tok;
            return 2;
        }
        return st;
    };

    try_emit = [&](int s, int64_t tok) -> int {
        auto& as = slots[static_cast<size_t>(s)];
        const auto& p = *as.req->params;
        if (tok_.is_stop_token(tok)) {
            if (in_reasoning_channel(as) &&
                static_cast<int>(as.req->res.gen_ids.size()) + 64 < as.limit) {
                return trigger_think_switch(s);
            }
            finish_slot(s, "stop", "", false);
            return 1;
        }
        as.req->res.gen_ids.push_back(tok);
        if (active_req_id_.load(std::memory_order_relaxed) == as.req->rid) {
            active_output_tokens_.store(as.req->res.gen_ids.size(), std::memory_order_relaxed);
        }
        active_seq_len_.store(df2_pos_of(s), std::memory_order_relaxed);
        active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
        as.generated_text += tok_.decode_one(tok, false);
        for (const auto& st : p.stop_sequences) {
            if (!st.empty() && as.generated_text.size() >= st.size() &&
                as.generated_text.compare(as.generated_text.size() - st.size(), st.size(), st) == 0) {
                finish_slot(s, "stop", st, false);
                return 1;
            }
        }
        if (as.req->on_token && !as.req->on_token(tok)) {
            finish_slot(s, "abort", "", true);
            return 1;
        }
        if (static_cast<int>(as.req->res.gen_ids.size()) >= as.limit) {
            finish_slot(s, "length", "", false);
            return 1;
        }
        if (p.think_budget > 0 && in_reasoning_channel(as) &&
            static_cast<int>(as.req->res.gen_ids.size()) >= p.think_budget) {
            return trigger_think_switch(s);
        }
        if (has_repeat_loop(as.req->res.gen_ids)) {
            const bool in_r = in_reasoning_channel(as);
            std::fprintf(stderr,
                "[MuseGlimmerHttpServer] repeat-loop breaker triggered (slot=%d gen=%zu in_reasoning=%d)\n",
                s, as.req->res.gen_ids.size(), in_r ? 1 : 0);
            if (in_r) {
                return trigger_think_switch(s);
            }
            finish_slot(s, "stop", "", false);
            return 1;
        }
        return 0;
    };

    auto evict_idle_slot_for_pages = [&](int skip_slot, uint64_t protect_snap_id) -> bool {
        // Protect dominant slot 0 by preferring idle non-dominant slots (s > 0) first.
        auto find_victim = [&](int start_s, int end_s) -> int {
            int victim = -1;
            uint64_t best_score = UINT64_MAX;
            for (int s = start_s; s < end_s; ++s) {
                if (s == skip_slot || slots[static_cast<size_t>(s)].occupied) continue;
                const int cpos = engine_.slot_pos(s);
                if (cpos <= 0) continue;
                const uint64_t bonus = (cpos >= 16384) ? 8ULL : 0ULL;
                const uint64_t score = slots[static_cast<size_t>(s)].last_used_seq + bonus;
                if (score < best_score) {
                    best_score = score;
                    victim = s;
                }
            }
            return victim;
        };
        int victim = allow_elastic ? find_victim(1, max_slots) : -1;
        if (victim < 0) victim = find_victim(0, max_slots);
        if (victim < 0) return false;
        stash_slot_with_df2(victim, protect_snap_id);
        engine_.reset_slot(victim);
        reset_slot_ff_meta(victim);
        if (can_df2_slot(victim)) {
            dflash_->reset_slot(victim);
            slot_df2_synced[static_cast<size_t>(victim)] = false;
        }
        return true;
    };

    while (true) {
        int active_count = 0;
        for (const auto& as : slots) {
            if (as.occupied) ++active_count;
        }
        // Reclaim aged transient small slots (s > 0, < 8K tok) so GPU pages return to dominant slot 0.
        if (allow_elastic && !engine_.fixed_frame_enabled() && transient_ttl_s > 0) {
            const auto now_tp = std::chrono::steady_clock::now();
            for (int s = 1; s < max_slots; ++s) {
                if (slots[static_cast<size_t>(s)].occupied) continue;
                const int sp = engine_.slot_pos(s);
                if (sp <= 0 || sp >= 8192) continue;
                const auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                    now_tp - slots[static_cast<size_t>(s)].last_used_tp).count();
                if (idle_s >= transient_ttl_s) {
                    if (sp >= 512) stash_slot_with_df2(s, 0);
                    engine_.reset_slot(s);
                    if (can_df2_slot(s)) {
                        dflash_->reset_slot(s);
                        slot_df2_synced[static_cast<size_t>(s)] = false;
                    }
                }
            }
        }
        {
            std::unique_lock<std::mutex> lk(batch_mtx_);
            if (active_count == 0 && batch_queue_.empty()) {
                int spill_s = -1;
                std::chrono::milliseconds spill_wait_ms(0);
                if (idle_spill_s > 0 && engine_.disk_spill_budget_bytes() > 0) {
                    const int min_tok = std::max(512, engine_.disk_spill_min_tokens());
                    const auto now_tp = std::chrono::steady_clock::now();
                    for (int s = 0; s < max_slots; ++s) {
                        const int sp = engine_.slot_pos(s);
                        if (sp < min_tok) continue;
                        if (slot_last_spilled_seq[static_cast<size_t>(s)] == slots[static_cast<size_t>(s)].last_used_seq &&
                            slot_last_spilled_pos[static_cast<size_t>(s)] == sp) {
                            continue;
                        }
                        if (slot_last_spilled_pos[static_cast<size_t>(s)] > 0 &&
                            std::abs(sp - slot_last_spilled_pos[static_cast<size_t>(s)]) < idle_spill_delta) {
                            continue;
                        }
                        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            now_tp - slots[static_cast<size_t>(s)].last_used_tp);
                        const auto target_ms = std::chrono::milliseconds(idle_spill_s * 1000LL);
                        const auto rem_ms = (elapsed_ms >= target_ms)
                            ? std::chrono::milliseconds(0)
                            : (target_ms - elapsed_ms);
                        if (spill_s < 0 || rem_ms < spill_wait_ms) {
                            spill_s = s;
                            spill_wait_ms = rem_ms;
                        }
                    }
                }
                if (spill_s >= 0) {
                    if (spill_wait_ms.count() > 0) {
                        batch_cv_.wait_for(lk, spill_wait_ms, [&] { return batch_stop_ || !batch_queue_.empty(); });
                    }
                    if (!batch_stop_ && batch_queue_.empty()) {
                        lk.unlock();
                        stash_slot_with_df2(spill_s, 0, /*keep_df2_sync=*/true);
                        continue;
                    }
                } else {
                    batch_cv_.wait(lk, [&] { return batch_stop_ || !batch_queue_.empty(); });
                }
            }
            if (batch_stop_ && active_count == 0 && batch_queue_.empty()) break;

            const bool has_df2 = has_df2_global;
            // Legacy blocking single-slot DFlash-2 bypass (only when elastic batching is explicitly disabled).
            if (!allow_elastic && active_count == 0 && batch_queue_.size() == 1 && has_df2) {
                batch_cv_.wait_for(lk, std::chrono::milliseconds(2),
                                   [&] { return batch_stop_ || batch_queue_.size() > 1; });
            }
            if (!allow_elastic && active_count == 0 && batch_queue_.size() == 1 && has_df2) {
                BatchRequest* r = batch_queue_.front();
                batch_queue_.pop_front();
                queue_depth_.store(batch_queue_.size(), std::memory_order_relaxed);
                lk.unlock();
                // Spill warm idle slots > 0 into Host RAM only if one is a better prefix match
                // than slot 0, or if we need their global KV pages for this request.
                size_t s0_raw = 0;
                bool s0_clamped = false;
                const size_t s0_lcp = compute_lcp_for_slot(0, *r->prompt_ids, s0_raw, s0_clamped);
                int best_other_s = -1;
                size_t best_other_lcp = s0_lcp + 512;
                for (int s = 1; s < max_slots; ++s) {
                    if (engine_.slot_pos(s) <= 0) continue;
                    size_t o_raw = 0;
                    bool o_clamped = false;
                    const size_t o_lcp = compute_lcp_for_slot(s, *r->prompt_ids, o_raw, o_clamped);
                    if (o_lcp > best_other_lcp) {
                        best_other_lcp = o_lcp;
                        best_other_s = s;
                    }
                }
                if (best_other_s > 0) {
                    (void)engine_.stash_slot_prefix(best_other_s);
                    engine_.reset_slot(best_other_s);
                    reset_slot_ff_meta(best_other_s);
                }
                const int solo_need_toks = (best_other_s > 0)
                    ? (static_cast<int>(r->prompt_ids->size()) + 64)
                    : (std::max(0, static_cast<int>(r->prompt_ids->size()) - static_cast<int>(s0_lcp)) + 64);
                while (!engine_.can_allocate_tokens(solo_need_toks)) {
                    if (!evict_idle_slot_for_pages(0, 0)) break;
                }
                r->res = run_generation(r->rid, *r->prompt_ids, *r->params, r->rng_state, r->on_token, false,
                                        r->should_abort, r->session_id,
                                        r->visual_spans ? *r->visual_spans : std::vector<VisualEmbedSpan>{});
                {
                    std::lock_guard<std::mutex> rlk(r->mtx);
                    r->done = true;
                }
                r->cv.notify_one();
                continue;
            }

            while (!batch_queue_.empty() && active_count < max_slots) {
                BatchRequest* r = batch_queue_.front();
                const auto& pids = *r->prompt_ids;

                // If another slot is actively prefilling a shared prefix >= 512 tokens with this
                // queued request and hasn't reached the shared boundary yet, let that leader slot
                // finish the shared prefix first so this sibling can CoW-fork it in ~0.1 ms!
                bool wait_for_leader_cow = false;
                if (std::getenv("NEFON_NO_COW_PREFIX") == nullptr) {
                    for (int s = 0; s < max_slots; ++s) {
                        const auto& ls = slots[static_cast<size_t>(s)];
                        if (!ls.occupied || !ls.prefilling || ls.req == nullptr) continue;
                        const size_t lcp = hf::compute_token_lcp(*ls.req->prompt_ids, pids);
                        const size_t aligned_lcp = (lcp >= 1 && lcp == pids.size()) ? ((lcp - 1) & ~size_t(127)) : (lcp & ~size_t(127));
                        if (aligned_lcp >= 512 && static_cast<size_t>(engine_.slot_pos(s)) < aligned_lcp) {
                            if (slots[static_cast<size_t>(s)].prefill_shared_ckpt == 0 ||
                                aligned_lcp < slots[static_cast<size_t>(s)].prefill_shared_ckpt) {
                                slots[static_cast<size_t>(s)].prefill_shared_ckpt = aligned_lcp;
                            }
                            wait_for_leader_cow = true;
                            break;
                        }
                    }
                }
                if (wait_for_leader_cow) break;

                // 1. Find best matching warm idle GPU slot
                int best_gpu_s = -1;
                size_t best_gpu_lcp = 0;
                size_t best_gpu_raw = 0;
                size_t best_gpu_hist_end = 0;
                int64_t best_gpu_omit_delta = 0;
                size_t best_gpu_omit_raw_lcp = 0;
                bool best_gpu_clamped = false;
                bool best_gpu_media_omit = false;
                const bool allow_media_omit_reuse =
                    engine_.fixed_frame_enabled() && (std::getenv("NEFON_NO_MEDIA_OMIT_REUSE") == nullptr);
                // Track the idle warm slot with the largest history for prefix-diff diagnostics
                // (captured before any slot reset/restore overwrites its token history).
                int diag_s = -1;
                size_t diag_hist_len = 0;
                size_t diag_raw_lcp = 0;
                int diag_cpos = 0;
                int diag_p_end = 0;
                for (int s = 0; s < max_slots; ++s) {
                    if (slots[static_cast<size_t>(s)].occupied) continue;
                    size_t raw_lcp = 0;
                    bool clamped = false;
                    size_t lcp = compute_lcp_for_slot(s, pids, raw_lcp, clamped);
                    size_t hist_end = lcp;
                    int64_t omit_delta = 0;
                    size_t omit_raw_lcp = 0;
                    bool is_media_omit = false;
                    const auto& shist = engine_.slot_history(s);
                    const size_t hlen = shist.size();
                    if (lcp == 0 && allow_media_omit_reuse && hlen >= 8192) {
                        const int ck_raw = engine_.slot_swa_ckpt_raw_pos(s);
                        auto al = hf::find_media_omission_suffix_alignment(
                            shist, pids, raw_lcp, vocab_size,
                            (ck_raw > 0) ? static_cast<size_t>(ck_raw) : 0);
                        if (al.matched) {
                            bool al_clamped = false;
                            if (ck_raw > 0 && al.hist_end > static_cast<size_t>(ck_raw) &&
                                (hlen - al.hist_end) > static_cast<size_t>(engine_.swa_slack())) {
                                al.hist_end = static_cast<size_t>(ck_raw);
                                al.prompt_end = static_cast<size_t>(static_cast<int64_t>(ck_raw) + al.delta);
                                al_clamped = true;
                            }
                            if (al.prompt_end > 0 &&
                                engine_.can_reuse_prefix_slot(s, static_cast<int>(al.hist_end))) {
                                lcp = al.prompt_end;
                                hist_end = al.hist_end;
                                omit_delta = al.delta;
                                omit_raw_lcp = raw_lcp;
                                clamped = al_clamped;
                                is_media_omit = true;
                            }
                        }
                    }
                    if (hlen >= 1024 && (diag_s < 0 || hlen > diag_hist_len)) {
                        diag_s = s;
                        diag_hist_len = hlen;
                        diag_raw_lcp = raw_lcp;
                        diag_cpos = engine_.slot_pos(s);
                        diag_p_end = engine_.slot_photon_compressed_end(s);
                    }
                    if (lcp > best_gpu_lcp) {
                        best_gpu_lcp = lcp;
                        best_gpu_raw = is_media_omit ? lcp : raw_lcp;
                        best_gpu_hist_end = hist_end;
                        best_gpu_omit_delta = omit_delta;
                        best_gpu_omit_raw_lcp = omit_raw_lcp;
                        best_gpu_clamped = clamped;
                        best_gpu_media_omit = is_media_omit;
                        best_gpu_s = s;
                    }
                }

                // Protect dominant warm slot 0 (>= 4K tok) from being truncated by a shorter side
                // prompt that merely shares a small system-prompt prefix (< slot0_logical - 4096).
                const size_t slot0_logical = std::max(
                    static_cast<size_t>(std::max(0, engine_.slot_pos(0))),
                    engine_.slot_history(0).size());
                if (allow_elastic && best_gpu_s == 0 && slot0_logical >= 4096 &&
                    best_gpu_lcp + 4096 < slot0_logical &&
                    pids.size() < slot0_logical) {
                    best_gpu_s = -1;
                    best_gpu_lcp = 0;
                    best_gpu_raw = 0;
                    best_gpu_clamped = false;
                    best_gpu_media_omit = false;
                }

                // 1b. Check CoW shared-prefix fork from ANY slot (occupied or idle) on GPU!
                int best_cow_s = -1;
                size_t best_cow_lcp = 0;
                if (std::getenv("NEFON_NO_COW_PREFIX") == nullptr) {
                    for (int s = 0; s < max_slots; ++s) {
                        const auto& hist = engine_.slot_history(s);
                        if (hist.size() < 256) continue;
                        size_t lcp = hf::compute_token_lcp(hist, pids);
                        if (lcp == pids.size() && lcp > 0) --lcp;
                        const size_t aligned = lcp & ~size_t(127);
                        if (aligned >= 256 && aligned > best_cow_lcp &&
                            engine_.can_fork_prefix_from_slot(s, static_cast<int>(aligned))) {
                            best_cow_lcp = aligned;
                            best_cow_s = s;
                        }
                    }
                }

                // 2. Check Host-RAM prefix snapshot cache
                uint64_t host_snap_id = 0;
                size_t host_snap_lcp = 0;
                const bool has_host_match =
                    engine_.find_best_host_prefix(pids, 256, host_snap_id, host_snap_lcp);
                const bool use_cow_fork = (best_cow_s >= 0) &&
                    (best_gpu_s < 0 || best_cow_lcp > best_gpu_lcp + 256) &&
                    (!has_host_match || best_cow_lcp + 256 >= host_snap_lcp);
                const bool prefer_host = !use_cow_fork &&
                    has_host_match && (best_gpu_s < 0 || host_snap_lcp > best_gpu_raw + 512);

                // 3. Pick target idle slot (pinning dominant warm slot 0 against short side prompts,
                // while letting a new >= 16K dominant session preempt a stale/unused slot 0 such as
                // a --session-resume snapshot from an earlier conversation, stashing it to Host RAM).
                int chosen_s = -1;
                if (!use_cow_fork && !prefer_host && best_gpu_s >= 0) {
                    chosen_s = best_gpu_s;
                } else {
                    const bool slot0_stale = (slots[0].last_used_seq == 0) ||
                        (slot0_pin_ttl_s > 0 &&
                         std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::steady_clock::now() - slots[0].last_used_tp).count() >= slot0_pin_ttl_s);
                    const bool slot0_protected =
                        hf::fixed_frame::FixedFrameSlotController::is_slot0_protected(
                            allow_elastic, slots[0].occupied, slot0_stale,
                            slot0_logical, pids.size(), prefer_host, host_snap_lcp);
                    const int s_start = slot0_protected ? 1 : 0;
                    // Promote eligible new/dominant requests to slot 0 whenever slot 0 is idle & unprotected
                    // (solo arrival, >= 4K prompt, or >= 16K host restore) so they get Gear 1 DFlash-2!
                    if (allow_elastic && !slot0_protected && !slots[0].occupied &&
                        !(use_cow_fork && best_cow_s == 0) &&
                        (active_count == 0 || pids.size() >= 4096 || (prefer_host && host_snap_lcp >= 16384))) {
                        chosen_s = 0;
                    }
                    if (chosen_s < 0) {
                        for (int s = s_start; s < max_slots; ++s) {
                            if (!slots[static_cast<size_t>(s)].occupied && engine_.slot_pos(s) == 0) {
                                chosen_s = s;
                                break;
                            }
                        }
                    }
                    if (chosen_s < 0) {
                        uint64_t best_score = UINT64_MAX;
                        for (int s = s_start; s < max_slots; ++s) {
                            if (slots[static_cast<size_t>(s)].occupied) continue;
                            if (use_cow_fork && s == best_cow_s) continue;
                            const int cpos = engine_.slot_pos(s);
                            const uint64_t bonus = (cpos >= 16384) ? 8ULL : 0ULL;
                            const uint64_t score = slots[static_cast<size_t>(s)].last_used_seq + bonus;
                            if (score < best_score) {
                                best_score = score;
                                chosen_s = s;
                            }
                        }
                    }
                    // Fallback to slot 0 only if all non-dominant slots 1..N-1 are occupied.
                    if (chosen_s < 0 && slot0_protected && !slots[0].occupied && !(use_cow_fork && best_cow_s == 0)) {
                        chosen_s = 0;
                    }
                }
                if (chosen_s < 0) break;

                // 4. Ensure enough global KV pages (evicting other idle warm slots to Host RAM first)
                const bool gpu_direct_hit = (!use_cow_fork && !prefer_host && best_gpu_s == chosen_s && best_gpu_lcp > 0);
                const int cur_chosen_toks = engine_.slot_pos(chosen_s);
                const int need_extra_toks = gpu_direct_hit
                    ? std::max(0, static_cast<int>(pids.size()) - static_cast<int>(best_gpu_lcp))
                    : (use_cow_fork
                        ? std::max(0, static_cast<int>(pids.size()) - static_cast<int>(best_cow_lcp))
                        : std::max(0, static_cast<int>(pids.size()) - cur_chosen_toks));
                while (!engine_.can_allocate_tokens(need_extra_toks + 16)) {
                    if (!evict_idle_slot_for_pages(chosen_s, has_host_match ? host_snap_id : 0)) {
                        break;
                    }
                }
                if (active_count > 0 && !engine_.can_allocate_tokens(need_extra_toks + 16)) {
                    break;
                }

                // Check if any remaining queued sibling shares a >= 512-tok prefix with this leader request.
                size_t sibling_shared_ckpt = 0;
                if (std::getenv("NEFON_NO_COW_PREFIX") == nullptr && batch_queue_.size() > 1) {
                    for (size_t qi = 1; qi < batch_queue_.size(); ++qi) {
                        const auto& qp = *batch_queue_[qi]->prompt_ids;
                        size_t lcp = hf::compute_token_lcp(pids, qp);
                        if (lcp == pids.size() && lcp > 0) --lcp;
                        const size_t aligned = lcp & ~size_t(127);
                        if (aligned >= 512 && (sibling_shared_ckpt == 0 || aligned < sibling_shared_ckpt)) {
                            sibling_shared_ckpt = aligned;
                        }
                    }
                }

                batch_queue_.pop_front();
                queue_depth_.store(batch_queue_.size(), std::memory_order_relaxed);
                ++active_count;
                lk.unlock();

                auto& as = slots[static_cast<size_t>(chosen_s)];
                as.occupied = true;
                as.prefilling = false;
                as.req = r;
                as.t_start = std::chrono::steady_clock::now();
                as.prefill_offset = 0;
                as.prefill_aligned_ckpt = 0;
                as.prefill_shared_ckpt = sibling_shared_ckpt;
                as.prefill_ms_acc = 0.0;
                as.think_budget_hit = false;
                if (!pids.empty()) {
                    const size_t tail_n = std::min<size_t>(pids.size(), 8);
                    std::string tail;
                    for (size_t ti = pids.size() - tail_n; ti < pids.size(); ++ti) {
                        tail += tok_.decode_one(pids[ti], false);
                    }
                    if (tail.find("to=user<|message|>") != std::string::npos) {
                        as.think_budget_hit = true;
                    }
                }
                as.generated_text.clear();

                if (pids.empty() || static_cast<int>(pids.size()) >= engine_.max_seq_len()) {
                    as.t_decode_start = std::chrono::steady_clock::now();
                    finish_slot(chosen_s, "length", "", false);
                    --active_count;
                } else {
                    const size_t prev_hist = engine_.slot_history(chosen_s).size();
                    // Snapshot small token window around diag_raw_lcp before chosen_s is mutated.
                    std::vector<int64_t> diag_h_win;
                    size_t diag_win_start = 0;
                    if (diag_s >= 0) {
                        const auto& dh = engine_.slot_history(diag_s);
                        diag_win_start = (diag_raw_lcp > 6) ? (diag_raw_lcp - 6) : 0;
                        const size_t eh = std::min(dh.size(), diag_raw_lcp + 6);
                        if (diag_win_start < eh) {
                            diag_h_win.assign(dh.begin() + static_cast<ptrdiff_t>(diag_win_start),
                                              dh.begin() + static_cast<ptrdiff_t>(eh));
                        }
                    }
                    const auto t_prep0 = std::chrono::steady_clock::now();
                    size_t hit_lcp = 0;
                    size_t raw_lcp_used = best_gpu_raw;
                    bool swa_clamped = best_gpu_clamped;
                    bool host_restored = false;
                    const bool df2_ok = can_df2_slot(chosen_s);
                    const size_t reuse_target = best_gpu_media_omit ? best_gpu_hist_end : best_gpu_lcp;
                    bool media_omit_reused = false;
                    if (use_cow_fork) {
                        if (engine_.slot_pos(chosen_s) >= 512) {
                            stash_slot_with_df2(chosen_s, 0);
                        }
                        if (df2_ok) {
                            slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                        }
                        if (engine_.fork_prefix_from_slot(chosen_s, best_cow_s, static_cast<int>(best_cow_lcp))) {
                            hit_lcp = best_cow_lcp;
                            raw_lcp_used = best_cow_lcp;
                            swa_clamped = false;
                            if (df2_ok) {
                                if (can_df2_slot(best_cow_s) && slot_df2_synced[static_cast<size_t>(best_cow_s)] &&
                                    dflash_->copy_slot_kv(chosen_s, best_cow_s, engine_.slot_pos(chosen_s))) {
                                    slot_df2_synced[static_cast<size_t>(chosen_s)] = true;
                                } else {
                                    dflash_->reset_slot(chosen_s);
                                }
                            }
                        } else {
                            engine_.reset_slot(chosen_s);
                            reset_slot_ff_meta(chosen_s);
                            if (df2_ok) dflash_->reset_slot(chosen_s);
                        }
                    } else if (gpu_direct_hit && engine_.try_reuse_prefix_slot(chosen_s, static_cast<int>(reuse_target))) {
                        hit_lcp = best_gpu_lcp;
                        if (best_gpu_media_omit) {
                            engine_.rebind_compacted_prefix_history(chosen_s, pids.data(), best_gpu_lcp);
                            media_omit_reused = true;
                            std::fprintf(stderr,
                                "[MediaOmitReuse] rid=%llu slot=%d raw_lcp=%zu hist_end=%zu -> hit=%zu (delta=%lld, saved=%zu tok)\n",
                                static_cast<unsigned long long>(r->rid), chosen_s,
                                best_gpu_omit_raw_lcp, best_gpu_hist_end, best_gpu_lcp,
                                static_cast<long long>(best_gpu_omit_delta),
                                (best_gpu_lcp > best_gpu_omit_raw_lcp) ? (best_gpu_lcp - best_gpu_omit_raw_lcp) : size_t(0));
                            if (df2_ok) {
                                dflash_->reset_slot(chosen_s);
                                slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                            }
                        } else if (df2_ok) {
                            if (!slot_df2_synced[static_cast<size_t>(chosen_s)] ||
                                !dflash_->restore_checkpoint_slot(chosen_s, df2_pos_of(chosen_s))) {
                                dflash_->reset_slot(chosen_s);
                                slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                            }
                        }
                    } else {
                        if (engine_.slot_pos(chosen_s) >= 512) {
                            stash_slot_with_df2(chosen_s, has_host_match ? host_snap_id : 0);
                        }
                        std::vector<uint8_t> df2_kv, df2_ckpt_kv;
                        int df2_pos = 0, df2_ckpt_pos = 0;
                        const bool want_df2_restore = df2_ok;
                        if (has_host_match && engine_.restore_host_prefix_to_slot(
                                chosen_s, host_snap_id,
                                want_df2_restore ? &df2_kv : nullptr, want_df2_restore ? &df2_pos : nullptr,
                                want_df2_restore ? &df2_ckpt_kv : nullptr, want_df2_restore ? &df2_ckpt_pos : nullptr)) {
                            if (want_df2_restore) {
                                if (!df2_kv.empty() && df2_pos > 0 &&
                                    dflash_->import_kv_snapshot_slot(chosen_s, df2_kv, df2_pos,
                                                                     df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv,
                                                                     df2_ckpt_pos)) {
                                    slot_df2_synced[static_cast<size_t>(chosen_s)] = true;
                                } else {
                                    dflash_->reset_slot(chosen_s);
                                    slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                                }
                            }
                            size_t h_raw = 0;
                            bool h_clamped = false;
                            const size_t h_lcp = compute_lcp_for_slot(chosen_s, pids, h_raw, h_clamped);
                            if (h_lcp > 0 && engine_.try_reuse_prefix_slot(chosen_s, static_cast<int>(h_lcp))) {
                                hit_lcp = h_lcp;
                                raw_lcp_used = h_raw;
                                swa_clamped = h_clamped;
                                host_restored = true;
                                reset_slot_ff_meta(chosen_s);
                                if (want_df2_restore && (!slot_df2_synced[static_cast<size_t>(chosen_s)] ||
                                                         !dflash_->restore_checkpoint_slot(chosen_s, df2_pos_of(chosen_s)))) {
                                    dflash_->reset_slot(chosen_s);
                                    slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                                }
                            } else {
                                engine_.reset_slot(chosen_s);
                                reset_slot_ff_meta(chosen_s);
                                if (want_df2_restore) {
                                    dflash_->reset_slot(chosen_s);
                                    slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                                }
                            }
                        } else {
                            engine_.reset_slot(chosen_s);
                            reset_slot_ff_meta(chosen_s);
                            if (df2_ok) {
                                dflash_->reset_slot(chosen_s);
                                slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                            }
                        }
                    }
                    if (hit_lcp > 0 && engine_.fixed_frame_enabled()) {
                        const int sys_end = find_muse_system_eot_pos(tok_, pids);
                        const int u1_end = find_muse_first_user_eot_pos(tok_, pids, sys_end);
                        if (u1_end > 0 && static_cast<int>(hit_lcp) < u1_end) {
                            // Prefix rewound before the first user turn closed (e.g. new session sharing
                            // only the system prompt): re-pin Sub-band 1 for this session's own task.
                            reset_slot_ff_meta(chosen_s);
                        }
                        if (ff_ctrl.meta(chosen_s).pinned_tool_len == 0 &&
                            engine_.slot_pos(chosen_s) >= engine_.fixed_frame_config().recalled_start()) {
                            ff_ctrl.meta(chosen_s).pinned_tool_len =
                                pin_fixed_frame_tool_schemas(engine_, tok_, chosen_s, pids);
                        }
                        update_slot_known_files(chosen_s, pids, sys_end, static_cast<int>(hit_lcp));
                    }
                    bool did_bloom_rehydrate = false;
                    if (hit_lcp > 0 && engine_.slot_has_compressed_spans(chosen_s)) {
                        std::vector<std::pair<int, int>> esc_spans;
                        std::vector<std::string> esc_syms;
                        if (check_slot_bloom_spill_escalation(
                                engine_, tok_, chosen_s, pids, hit_lcp,
                                total_bloom_probes_, total_bloom_hits_,
                                total_bloom_fp_filtered_, total_bloom_escalations_,
                                esc_spans, esc_syms)) {
                            r->res.spill_status = "escalated";
                            if (engine_.fixed_frame_enabled()) {
                                did_bloom_rehydrate = maybe_rehydrate_fixed_frame_bloom_spans(
                                    engine_, tok_, chosen_s, pids, hit_lcp, esc_syms,
                                    ff_ctrl, total_bloom_fp_filtered_);
                            } else {
                                engine_.reset_slot(chosen_s);
                                reset_slot_ff_meta(chosen_s);
                                if (df2_ok) {
                                    dflash_->reset_slot(chosen_s);
                                    slot_df2_synced[static_cast<size_t>(chosen_s)] = false;
                                }
                                engine_.add_slot_pinned_exact_ranges(chosen_s, esc_spans);
                                hit_lcp = 0;
                            }
                        }
                    }
                    if (!did_bloom_rehydrate && hit_lcp > 0 && engine_.fixed_frame_enabled()) {
                        const int sys_end = find_muse_system_eot_pos(tok_, pids);
                        (void)ff_ctrl.refresh_known_files_subband2(
                            chosen_s, engine_.fixed_frame_config(), engine_.slot_pos(chosen_s),
                            sys_end, hit_lcp,
                            [&](const std::string& s) { return tok_.encode(s, true); },
                            [&](int s, const int64_t* t, int n, int off, bool mask) {
                                engine_.rehydrate_fixed_frame_recalled(s, t, n, off, mask);
                            });
                    }
                    const auto t_prep1 = std::chrono::steady_clock::now();
                    as.prefill_ms_acc = std::chrono::duration<double, std::milli>(t_prep1 - t_prep0).count();
                    r->res.prefix_hit = hit_lcp;
                    r->res.prefix_miss_reason = media_omit_reused
                        ? (swa_clamped ? "hit_media_omit_swa_clamped" : "hit_media_omit")
                        : hf::classify_prefix_miss_reason(
                              prev_hist, raw_lcp_used, hit_lcp, swa_clamped, false, false, false, host_restored);
                    {
                        const char* pd_env = std::getenv("NEFON_PREFIX_DIFF_LOG");
                        const bool force_diff_log = (pd_env && pd_env[0] != '\0' && std::atoi(pd_env) != 0);
                        if (diag_s >= 0 &&
                            (hit_lcp + 4096 < std::min(diag_hist_len, pids.size()) || force_diff_log)) {
                            auto fmt_toks = [&](const int64_t* ptr, size_t n) {
                                std::string out;
                                for (size_t i = 0; i < n; ++i) {
                                    const int64_t tid = ptr[i];
                                    if (tid < 0 || tid >= vocab_size) {
                                        char buf[32];
                                        std::snprintf(buf, sizeof(buf), "<vis:%llx>",
                                                      static_cast<unsigned long long>(tid));
                                        out += buf;
                                    } else {
                                        std::string s = tok_.decode_one(tid, false);
                                        for (char ch : s) {
                                            if (ch == '\n') out += "\\n";
                                            else if (ch == '\r') out += "\\r";
                                            else if (ch == '\t') out += "\\t";
                                            else out.push_back(ch);
                                        }
                                    }
                                }
                                if (out.size() > 96) out.resize(96);
                                return out;
                            };
                            const std::string ctx_h = fmt_toks(diag_h_win.data(), diag_h_win.size());
                            const size_t ep = std::min(pids.size(), diag_raw_lcp + 6);
                            const std::string ctx_p = (diag_win_start < ep)
                                ? fmt_toks(pids.data() + diag_win_start, ep - diag_win_start)
                                : std::string();
                            const std::string snippet =
                                "rid=" + std::to_string(r->rid) +
                                " slot=" + std::to_string(diag_s) +
                                " hist=" + std::to_string(diag_hist_len) +
                                " prompt=" + std::to_string(pids.size()) +
                                " raw_lcp=" + std::to_string(diag_raw_lcp) +
                                " hit=" + std::to_string(hit_lcp) +
                                " cpos=" + std::to_string(diag_cpos) +
                                " p_end=" + std::to_string(diag_p_end) +
                                " vis=" + std::to_string((r->visual_spans ? r->visual_spans->size() : 0)) +
                                " h=[" + ctx_h + "] p=[" + ctx_p + "]";
                            std::fprintf(stderr, "[PrefixDiff] %s\n", snippet.c_str());
                            std::lock_guard<std::mutex> dlk(stats_mtx_);
                            last_prefix_diff_snippet_ = snippet;
                        }
                    }
                    as.prefill_offset = hit_lcp;
                    as.prefilling = true;
                    if (r->visual_spans && !r->visual_spans->empty()) {
                        engine_.set_slot_visual_spans(chosen_s, *r->visual_spans);
                    } else {
                        engine_.clear_slot_visual_spans(chosen_s);
                    }
                    as.prefill_tap_start = pids.size();
                    as.prefill_rehydrate_at = 0;
                    if (engine_.fixed_frame_enabled() &&
                        (hit_lcp == 0 || host_restored) &&
                        pids.size() > static_cast<size_t>(engine_.fixed_frame_config().frame_cap()) &&
                        pids.size() > hit_lcp + 256) {
                        const size_t tail_q = std::min<size_t>(256, (pids.size() - hit_lcp) / 4);
                        as.prefill_rehydrate_at = pids.size() - tail_q;
                    }
                    if (df2_ok) {
                        const size_t rem = pids.size() - hit_lcp;
                        const size_t df2_win = static_cast<size_t>(std::max(512, dflash_->swa_window()));
                        const size_t tap_win = (slot_df2_synced[static_cast<size_t>(chosen_s)] && rem <= df2_win)
                            ? rem
                            : std::min<size_t>(rem, df2_win);
                        as.prefill_tap_start = pids.size() - tap_win;
                    }
                    if (engine_.use_kvarn_global()) {
                        const int cur_p = engine_.slot_pos(chosen_s);
                        const int rem = static_cast<int>(pids.size() - hit_lcp);
                        const int aligned_end = ((cur_p + rem) & ~127) - cur_p;
                        if (aligned_end > 0 && aligned_end < rem) {
                            as.prefill_aligned_ckpt = hit_lcp + static_cast<size_t>(aligned_end);
                        }
                    }
                    refresh_live_telemetry();
                }
                lk.lock();
            }
        }

        // Advance prefilling slots: pack >= 2 short-delta prefills (sum <= 16, boundary-free)
        // into one batched_verify_step pass, otherwise advance one slot by a bounded chunk.
        int prefill_slot_idx = -1;
        size_t prefill_slot_rem = SIZE_MAX;
        int decoding_count = 0;
        std::vector<int> short_prefill_slots;
        int short_prefill_sum = 0;
        bool short_all_greedy = true;
        bool short_can_topk64 = allow_batch_topk64;
        const bool allow_prefill_pack = (std::getenv("NEFON_NO_BATCH_PREFILL_PACK") == nullptr);
        const bool allow_prefill_srpt = (std::getenv("NEFON_NO_PREFILL_SRPT") == nullptr);
        for (int s = 0; s < max_slots; ++s) {
            const auto& as = slots[static_cast<size_t>(s)];
            if (!as.occupied) continue;
            if (as.prefilling) {
                const size_t s_rem = as.req->prompt_ids->size() - as.prefill_offset;
                if (prefill_slot_idx < 0 || (allow_prefill_srpt && s_rem < prefill_slot_rem)) {
                    prefill_slot_idx = s;
                    prefill_slot_rem = s_rem;
                }
                if (allow_prefill_pack && as.prefill_shared_ckpt == 0 && as.prefill_aligned_ckpt == 0 &&
                    as.prefill_rehydrate_at == 0 &&
                    (!as.req->visual_spans || as.req->visual_spans->empty())) {
                    const int rem = static_cast<int>(as.req->prompt_ids->size() - as.prefill_offset);
                    const int sp = engine_.slot_pos(s);
                    const bool bdy_ok = (!engine_.use_kvarn_global() || (((sp & 127) + rem) < 128)) &&
                                        (!engine_.fixed_frame_enabled() || (sp + rem <= engine_.fixed_frame_config().frame_cap()));
                    if (rem >= 1 && rem <= 12 && bdy_ok && (short_prefill_sum + rem) <= 16) {
                        const auto& p = *as.req->params;
                        const bool sg = (p.temperature <= 0.0f && !p.return_logprobs &&
                                         p.repeat_penalty == 1.0f && p.presence_penalty == 0.0f &&
                                         p.frequency_penalty == 0.0f);
                        const bool st = (!p.return_logprobs && p.repeat_penalty == 1.0f &&
                                         p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f &&
                                         p.min_p <= 0.0f && p.top_k <= 64);
                        if (sg || st) {
                            if (!sg) short_all_greedy = false;
                            if (!st) short_can_topk64 = false;
                            short_prefill_slots.push_back(s);
                            short_prefill_sum += rem;
                        }
                    }
                }
            } else {
                ++decoding_count;
            }
        }
        if (short_prefill_slots.size() >= 2 && (short_all_greedy || short_can_topk64)) {
            int p_slots[16];
            int p_pos[16];
            int64_t p_toks[16];
            int p_off[16];
            int p_len[16];
            int total_M = 0;
            const auto tp0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < short_prefill_slots.size(); ++i) {
                const int s = short_prefill_slots[i];
                auto& as = slots[static_cast<size_t>(s)];
                const auto& pids = *as.req->prompt_ids;
                const int rem = static_cast<int>(pids.size() - as.prefill_offset);
                const int sp = engine_.slot_pos(s);
                p_off[i] = total_M;
                p_len[i] = rem;
                for (int j = 0; j < rem; ++j) {
                    p_slots[total_M] = s;
                    p_pos[total_M]   = sp + j;
                    p_toks[total_M]  = pids[as.prefill_offset + static_cast<size_t>(j)];
                    ++total_M;
                }
            }
            int32_t out_argmax[16] = {};
            const bool use_topk = (!short_all_greedy && short_can_topk64);
            bool pack_any_taps = false;
            int p_base_pos[16] = {};
            for (size_t i = 0; i < short_prefill_slots.size(); ++i) {
                const int s = short_prefill_slots[i];
                p_base_pos[i] = df2_pos_of(s);
                if (can_df2_slot(s)) pack_any_taps = true;
            }
            engine_.batched_verify_step(
                p_slots, p_pos, p_toks, total_M, out_argmax,
                use_topk ? batch_topk_ids.data() : nullptr,
                use_topk ? batch_topk_vals.data() : nullptr,
                pack_any_taps ? dflash_->taps_buffer() : nullptr);
            const auto tp1 = std::chrono::steady_clock::now();
            const double pack_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            int acc_slots[16], acc_pos[16], acc_rows[16];
            int total_acc = 0;
            for (size_t i = 0; i < short_prefill_slots.size(); ++i) {
                const int s = short_prefill_slots[i];
                engine_.commit_slot_tokens(s, p_toks + p_off[i], p_len[i]);
                engine_.save_slot_prefill_checkpoint(s);
                if (can_df2_slot(s)) {
                    for (int j = 0; j < p_len[i]; ++j) {
                        acc_slots[total_acc] = s;
                        acc_pos[total_acc]   = p_base_pos[i] + j;
                        acc_rows[total_acc]  = p_off[i] + j;
                        ++total_acc;
                    }
                }
            }
            if (total_acc > 0) {
                dflash_->accept_context_batched(acc_slots, acc_pos, acc_rows, total_acc,
                                                dflash_->taps_buffer(), total_M);
                for (size_t i = 0; i < short_prefill_slots.size(); ++i) {
                    const int s = short_prefill_slots[i];
                    if (can_df2_slot(s)) {
                        dflash_->save_checkpoint_slot(s, df2_pos_of(s));
                        slot_df2_synced[static_cast<size_t>(s)] = true;
                    }
                }
            }
            for (size_t i = 0; i < short_prefill_slots.size(); ++i) {
                const int s = short_prefill_slots[i];
                auto& as = slots[static_cast<size_t>(s)];
                const auto& pids = *as.req->prompt_ids;
                const auto& p = *as.req->params;
                as.prefill_offset = pids.size();
                as.prefill_ms_acc += pack_ms;
                as.prefilling = false;
                as.req->res.prefill_ms = as.prefill_ms_acc;
                const int last_row = p_off[i] + p_len[i] - 1;
                int32_t tok = out_argmax[last_row];
                if (use_topk && p.temperature > 0.0f) {
                    tok = sample_topk_candidates(
                        batch_topk_ids.data() + static_cast<size_t>(last_row) * 64ULL,
                        batch_topk_vals.data() + static_cast<size_t>(last_row) * 64ULL,
                        64, p.temperature, p.top_p, p.top_k, as.req->rng_state);
                }
                const int max_avail = std::max(0, engine_.max_seq_len() - engine_.slot_pos(s) - 1);
                as.limit = std::min(p.max_tokens, max_avail);
                as.t_decode_start = tp1;
                as.mtp_hidden_row = last_row;
                if (allow_batch_spec) {
                    as.ngram.follow(pids.data(), pids.size());
                }
                if (as.limit <= 0) {
                    finish_slot(s, "length", "", false);
                } else {
                    refresh_live_telemetry();
                    if (try_emit(s, tok) == 0) {
                        as.next_tok = tok;
                    }
                }
            }
            prefill_slot_idx = -1;
        }

        if (prefill_slot_idx >= 0) {
            auto& as = slots[static_cast<size_t>(prefill_slot_idx)];
            BatchRequest* r = as.req;
            if (r->should_abort && r->should_abort()) {
                finish_slot(prefill_slot_idx, "abort", "", true);
                prefill_slot_idx = -1;
            }
        }
        if (prefill_slot_idx >= 0) {
            auto& as = slots[static_cast<size_t>(prefill_slot_idx)];
            BatchRequest* r = as.req;
            const auto& pids = *r->prompt_ids;

            // Multi-slot cold PHOTON-DSA fastpath: when PHOTON will actually compress a cold
            // prompt (>= photon_min_tokens), compress the head up to prefill_tap_start on ANY slot
            // in one PHOTON pass (~5-10x faster), then let prefill_slot_chunk feed the dense tail
            // into DFlash-2 taps + KVarN checkpoint cleanly. Opt out via NEFON_NO_MULTI_SLOT_PHOTON=1.
            const bool allow_multi_photon = (std::getenv("NEFON_NO_MULTI_SLOT_PHOTON") == nullptr);
            const size_t photon_head = can_df2_slot(prefill_slot_idx) ? as.prefill_tap_start : pids.size();
            const size_t photon_delta = (photon_head > as.prefill_offset) ? (photon_head - as.prefill_offset) : 0;
            // Never run a blocking multi-second monolithic prefill_slot() while another slot is
            // actively decoding (that stalls active decoders down to ~1-13 t/s and triggers client aborts).
            const bool slot_photon_ok = allow_multi_photon
                ? (decoding_count == 0)
                : (prefill_slot_idx == 0 && active_count == 1);
            // On warm fixed-frame turns, never PHOTON-pool fresh tool outputs/file reads (< 32K tokens):
            // 4x pooling a newly read file or `ls -R` blurs file paths and code details, triggering
            // re-read loops. Only use warm PHOTON for >=32K dumps.
            const bool offset_ok_for_photon = (as.prefill_offset == 0) ||
                (engine_.fixed_frame_enabled() &&
                 hf::fixed_frame::FixedFrameSlotController::should_allow_warm_photon(as.prefill_offset, photon_delta));
            const bool visual_ok_for_photon = engine_.fixed_frame_enabled() ||
                                              (!r->visual_spans || r->visual_spans->empty());
            if (slot_photon_ok &&
                visual_ok_for_photon &&
                offset_ok_for_photon && as.prefill_shared_ckpt == 0 &&
                photon_delta >= static_cast<size_t>(engine_.photon_min_tokens()) &&
                engine_.will_photon_compress(pids.data() + as.prefill_offset, static_cast<int>(photon_delta))) {
                const bool greedy = (r->params->temperature <= 0.0f);
                const bool is_full = (photon_head == pids.size());
                const bool was_cold = (as.prefill_offset == 0);
                if (was_cold && hf::atomic_tool_schema_enabled() && pids.size() >= 4096) {
                    engine_.add_slot_pinned_exact_ranges(
                        prefill_slot_idx,
                        hf::build_atomic_tool_pin_ranges_from_tokens(
                            pids.data(), static_cast<int>(pids.size()),
                            [&](int64_t id) { return tok_.decode_one(id, false); },
                            /*front_exact_tokens=*/512,
                            /*max_schemas=*/32,
                            /*max_pin_tokens=*/4096));
                }
                engine_.set_cancel_check(r->should_abort);
                engine_.set_prefill_progress_cb([&](int64_t done_raw) {
                    active_seq_len_.store(static_cast<int>(done_raw), std::memory_order_relaxed);
                    active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
                });
                const auto t0 = std::chrono::steady_clock::now();
                int32_t tok = engine_.prefill_slot(
                    prefill_slot_idx,
                    pids.data() + as.prefill_offset,
                    static_cast<int>(photon_delta),
                    (is_full && !greedy) ? logits_single.data() : nullptr,
                    (!is_full) ? (pids.data() + photon_head) : nullptr,
                    (!is_full) ? static_cast<int>(pids.size() - photon_head) : 0);
                index_slot_bloom_spill(engine_, tok_, prefill_slot_idx, pids);
                if (engine_.fixed_frame_enabled() && !is_full) {
                    if (was_cold || photon_delta >= hf::fixed_frame::FixedFrameSlotController::kWarmPhotonMinDelta) {
                        maybe_rehydrate_fixed_frame_slot(
                            engine_, tok_, prefill_slot_idx, pids, nullptr, &ff_ctrl);
                        as.prefill_rehydrate_at = 0;
                        const int sys_end = find_muse_system_eot_pos(tok_, pids);
                        update_slot_known_files(prefill_slot_idx, pids, sys_end, static_cast<int>(photon_head));
                    } else if (ff_ctrl.meta(prefill_slot_idx).pinned_tool_len == 0) {
                        ff_ctrl.meta(prefill_slot_idx).pinned_tool_len =
                            pin_fixed_frame_tool_schemas(engine_, tok_, prefill_slot_idx, pids);
                    }
                }
                engine_.set_prefill_progress_cb({});
                engine_.set_cancel_check({});
                const auto t1 = std::chrono::steady_clock::now();
                as.prefill_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (r->should_abort && r->should_abort()) {
                    engine_.reset_slot(prefill_slot_idx);
                    reset_slot_ff_meta(prefill_slot_idx);
                    if (can_df2_slot(prefill_slot_idx)) {
                        dflash_->reset_slot(prefill_slot_idx);
                        slot_df2_synced[static_cast<size_t>(prefill_slot_idx)] = false;
                    }
                    finish_slot(prefill_slot_idx, "abort", "", true);
                } else {
                    as.prefill_offset = photon_head;
                    active_seq_len_.store(df2_pos_of(prefill_slot_idx), std::memory_order_relaxed);
                    active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
                    if (!is_full) {
                        as.prefill_aligned_ckpt = 0;
                        if (engine_.use_kvarn_global()) {
                            const int cur_p = engine_.slot_pos(prefill_slot_idx);
                            const int rem = static_cast<int>(pids.size() - as.prefill_offset);
                            const int aligned_end = ((cur_p + rem) & ~127) - cur_p;
                            if (aligned_end > 0 && aligned_end < rem) {
                                as.prefill_aligned_ckpt = as.prefill_offset + static_cast<size_t>(aligned_end);
                            }
                        }
                    } else {
                        as.prefilling = false;
                        r->res.prefill_ms = as.prefill_ms_acc;
                        if (!greedy) {
                            tok = sample_logits(logits_single.data(), vocab_size,
                                                r->params->temperature, r->params->top_p, r->params->top_k, r->rng_state);
                        }
                        const int max_avail = std::max(0, engine_.max_seq_len() - engine_.slot_pos(prefill_slot_idx) - 1);
                        as.limit = std::min(r->params->max_tokens, max_avail);
                        as.t_decode_start = std::chrono::steady_clock::now();
                        as.mtp_hidden_row = -1;
                        if (allow_batch_spec) {
                            as.ngram.follow(pids.data(), pids.size());
                        }
                        if (as.limit <= 0) {
                            finish_slot(prefill_slot_idx, "length", "", false);
                        } else {
                            engine_.save_slot_prefill_checkpoint(prefill_slot_idx);
                            refresh_live_telemetry();
                            if (try_emit(prefill_slot_idx, tok) == 0) {
                                as.next_tok = tok;
                            }
                        }
                    }
                }
                prefill_slot_idx = -1;
            }
        }
        if (prefill_slot_idx >= 0) {
            auto& as = slots[static_cast<size_t>(prefill_slot_idx)];
            BatchRequest* r = as.req;
            const auto& pids = *r->prompt_ids;
            const size_t remaining = pids.size() - as.prefill_offset;
            size_t take = remaining;
            size_t eff_cap = static_cast<size_t>(prefill_chunk_cap);
            if (!prefill_chunk_cap_explicit && decoding_count == 0) {
                eff_cap = std::max(eff_cap, static_cast<size_t>(engine_.dense_chunk()));
            }
            if (eff_cap > 0 && take > eff_cap) {
                take = eff_cap;
            }
            if (as.prefill_shared_ckpt > as.prefill_offset &&
                as.prefill_offset + take > as.prefill_shared_ckpt) {
                take = as.prefill_shared_ckpt - as.prefill_offset;
            }
            if (as.prefill_aligned_ckpt > as.prefill_offset &&
                as.prefill_offset + take > as.prefill_aligned_ckpt) {
                take = as.prefill_aligned_ckpt - as.prefill_offset;
            }
            if (as.prefill_rehydrate_at > as.prefill_offset &&
                as.prefill_offset + take > as.prefill_rehydrate_at) {
                take = as.prefill_rehydrate_at - as.prefill_offset;
            }
            if (can_df2_slot(prefill_slot_idx) &&
                as.prefill_offset < as.prefill_tap_start &&
                as.prefill_offset + take > as.prefill_tap_start) {
                take = as.prefill_tap_start - as.prefill_offset;
            }
            const bool is_last = (as.prefill_offset + take == pids.size());
            const bool greedy = (r->params->temperature <= 0.0f && !r->params->return_logprobs &&
                                 r->params->repeat_penalty == 1.0f && r->params->presence_penalty == 0.0f &&
                                 r->params->frequency_penalty == 0.0f);
            const bool capture_df2_taps = (can_df2_slot(prefill_slot_idx) &&
                                           as.prefill_offset >= as.prefill_tap_start);
            const auto t0 = std::chrono::steady_clock::now();
            int32_t tok = engine_.prefill_slot_chunk(
                prefill_slot_idx,
                pids.data() + as.prefill_offset,
                static_cast<int>(take),
                is_last,
                (is_last && !greedy) ? logits_single.data() : nullptr,
                capture_df2_taps ? dflash_->taps_buffer() : nullptr,
                capture_df2_taps
                    ? std::function<void(int, int, const float*)>(
                          [&](int past_len, int chunk_len, const float* d_taps) {
                              dflash_->accept_context_slot(prefill_slot_idx, past_len, chunk_len, d_taps);
                          })
                    : std::function<void(int, int, const float*)>{});
            const bool hit_shared_ckpt = (as.prefill_shared_ckpt > 0 && as.prefill_offset + take == as.prefill_shared_ckpt && !is_last);
            const bool hit_aligned_ckpt = (as.prefill_aligned_ckpt > 0 && as.prefill_offset + take == as.prefill_aligned_ckpt && !is_last);
            // Always sync after each non-final prefill chunk so the CPU never piles multiple
            // seconds of async prefill chunks onto the GPU stream while decoding_count == 0
            // (which would block newly arrived warm requests / SRPT preemption for 4-5s).
            if (!is_last) {
                (void)cudaStreamSynchronize(engine_.stream());
            }
            const auto t1 = std::chrono::steady_clock::now();
            as.prefill_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
            as.prefill_offset += take;
            active_seq_len_.store(df2_pos_of(prefill_slot_idx), std::memory_order_relaxed);
            active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
            if (as.prefill_rehydrate_at > 0 && as.prefill_offset == as.prefill_rehydrate_at && !is_last) {
                index_slot_bloom_spill(engine_, tok_, prefill_slot_idx, pids);
                maybe_rehydrate_fixed_frame_slot(
                    engine_, tok_, prefill_slot_idx, pids, nullptr, &ff_ctrl);
                as.prefill_rehydrate_at = 0;
            }
            if (hit_shared_ckpt) {
                engine_.save_slot_prefill_checkpoint(prefill_slot_idx);
                as.prefill_shared_ckpt = 0;
            }
            if (hit_aligned_ckpt) {
                engine_.save_slot_prefill_checkpoint(prefill_slot_idx);
                if (can_df2_slot(prefill_slot_idx) && capture_df2_taps) {
                    dflash_->save_checkpoint_slot(prefill_slot_idx, df2_pos_of(prefill_slot_idx));
                }
            }
            if (is_last) {
                if (engine_.fixed_frame_enabled()) {
                    index_slot_bloom_spill(engine_, tok_, prefill_slot_idx, pids);
                }
                engine_.clear_slot_visual_spans(prefill_slot_idx);
                as.prefilling = false;
                r->res.prefill_ms = as.prefill_ms_acc;
                // With KVarN global pages, cross-page rewinds always align to 128 tokens, and
                // intra-page rewinds (<=127 tok) are already covered by live SWA slack. Skip the
                // redundant second D2H checkpoint when prefill_aligned_ckpt was just saved on this turn.
                const bool skip_dup_ckpt = (engine_.use_kvarn_global() && as.prefill_aligned_ckpt > 0 &&
                                            std::getenv("NEFON_ALWAYS_DOUBLE_SWA_CKPT") == nullptr);
                if (!skip_dup_ckpt) {
                    engine_.save_slot_prefill_checkpoint(prefill_slot_idx);
                }
                if (can_df2_slot(prefill_slot_idx)) {
                    dflash_->save_checkpoint_slot(prefill_slot_idx, df2_pos_of(prefill_slot_idx));
                    slot_df2_synced[static_cast<size_t>(prefill_slot_idx)] = true;
                }
                TokenLogprobEntry first_lp;
                if (!greedy) {
                    tok = sample_logits(logits_single.data(), vocab_size,
                                        r->params->temperature, r->params->top_p, r->params->top_k, r->rng_state,
                                        r->params->min_p, r->params->repeat_penalty,
                                        r->params->presence_penalty, r->params->frequency_penalty,
                                        &r->res.gen_ids,
                                        r->params->return_logprobs ? &first_lp : nullptr,
                                        r->params->top_logprobs);
                }
                const int max_avail = std::max(0, engine_.max_seq_len() - df2_pos_of(prefill_slot_idx) - 1);
                as.limit = std::min(r->params->max_tokens, max_avail);
                as.t_decode_start = std::chrono::steady_clock::now();
                as.mtp_hidden_row = -1;
                if (allow_batch_spec) {
                    as.ngram.follow(pids.data(), pids.size());
                }
                if (as.limit <= 0) {
                    finish_slot(prefill_slot_idx, "length", "", false);
                } else {
                    refresh_live_telemetry();
                    if (r->params->return_logprobs) {
                        r->res.token_logprobs.push_back(std::move(first_lp));
                    }
                    if (try_emit(prefill_slot_idx, tok) == 0) {
                        as.next_tok = tok;
                    }
                }
            }
        }

        // Short/warm prefill coalescing: when multiple companion slots have short suffixes
        // (<= 2048 tok, e.g. Turn 2+ warm restores or post-PHOTON DFlash-2 tails), finish
        // them before starting decode so all ready streams enter Gear 2 batched DFlash-2
        // together in lockstep (3-4x higher aggregate decode efficiency on 30B dense!).
        // Never stall an already-decoding stream that has produced > 4 tokens.
        if (std::getenv("NEFON_NO_PREFILL_COALESCE") == nullptr) {
            bool any_short_prefill = false;
            bool any_established_decode = false;
            for (int s = 0; s < max_slots; ++s) {
                const auto& sl = slots[static_cast<size_t>(s)];
                if (!sl.occupied || !sl.req) continue;
                if (sl.prefilling) {
                    const size_t rem = sl.req->prompt_ids->size() - sl.prefill_offset;
                    if (rem <= 2048) any_short_prefill = true;
                } else if (sl.req->res.gen_ids.size() > 4) {
                    any_established_decode = true;
                }
            }
            if (any_short_prefill && !any_established_decode) {
                continue;
            }
        }

        // Check remaining prefill work AFTER advancing prefill above to size Gear 1/2 decode burst:
        // - No remaining prefill -> burst = 1 (poll batch_queue_ every ~45 ms)
        // - Only short/warm prefill (<= 2048 tok) -> burst = 1 (fast lockstep convergence into Gear 2)
        // - Long cold prefill (> 2048 tok) -> burst = decode_burst_cap (keeps active decode smooth & >60% speed)
        bool any_prefill_rem = false;
        size_t min_prefill_rem = SIZE_MAX;
        for (int s = 0; s < max_slots; ++s) {
            const auto& sl = slots[static_cast<size_t>(s)];
            if (!sl.occupied || !sl.prefilling || !sl.req) continue;
            any_prefill_rem = true;
            const size_t rem = sl.req->prompt_ids->size() - sl.prefill_offset;
            if (rem < min_prefill_rem) min_prefill_rem = rem;
        }
        const bool long_prefill_pending = any_prefill_rem && (min_prefill_rem > 2048);

        // Gear 1 (Elastic Solo Turbo): when a single synced slot (slot 0 or any multi-slot DF2 slot)
        // is decoding, run full 16-token DFlash-2 (100-150+ t/s) while polling batch_queue_ every
        // ~30 ms so incoming companion streams are admitted immediately.
        int decoding_now = 0;
        int solo_s = -1;
        for (int s = 0; s < max_slots; ++s) {
            if (slots[static_cast<size_t>(s)].occupied && !slots[static_cast<size_t>(s)].prefilling) {
                ++decoding_now;
                solo_s = s;
            }
        }
        bool ran_gear1_df2 = false;
        if (decoding_now == 1 && solo_s >= 0 && can_df2_slot(solo_s) &&
            slot_df2_synced[static_cast<size_t>(solo_s)]) {
            auto& as = slots[static_cast<size_t>(solo_s)];
            const auto& p = *as.req->params;
            const int B_df2 = dflash_->block_size();
            const char* env_verify_b = std::getenv("NEFON_MUSE_VERIFY_B");
            const bool has_explicit_verify_b = (env_verify_b && env_verify_b[0] != '\0');
            const bool adaptive_verify_b = (!has_explicit_verify_b &&
                                            std::getenv("NEFON_NO_ADAPTIVE_VERIFY_B") == nullptr &&
                                            (std::getenv("NEFON_ADAPTIVE_VERIFY_B") != nullptr ||
                                             []() {
                                                 static const bool v = []() {
                                                     int dev = 0;
                                                     cudaDeviceProp prop{};
                                                     if (cudaGetDevice(&dev) == cudaSuccess &&
                                                         cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                                                         return (prop.integrated != 0 &&
                                                                 prop.multiProcessorCount > 0 &&
                                                                 prop.multiProcessorCount <= 16);
                                                     }
                                                     return false;
                                                 }();
                                                 return v;
                                             }()));
            const int max_tree_B = [&]() {
                if (has_explicit_verify_b) {
                    const int v = std::atoi(env_verify_b);
                    if (v <= 8) return std::min(B_df2, 8);
                    if (v <= 16) return B_df2;
                    if (v >= 32) return (B_df2 == 16 && engine_.supports_verify_b32()) ? 32 : B_df2;
                }
                return B_df2;
            }();
            const int max_ngram_B = [&]() {
                if (has_explicit_verify_b && std::atoi(env_verify_b) <= 16) {
                    return std::min(B_df2, std::max(8, std::atoi(env_verify_b)));
                }
                return (B_df2 == 16 && engine_.supports_verify_b32()) ? 32 : B_df2;
            }();
            const int max_verify_B = std::max(max_tree_B, max_ngram_B);
            const float df2_expand_floor = []() {
                if (const char* ef = std::getenv("NEFON_DF2_EXPAND_FLOOR"); ef && ef[0] != '\0') {
                    return std::max(0.0f, static_cast<float>(std::atof(ef)));
                }
                return 0.08f;
            }();
            const bool use_echo_fastpath = (std::getenv("NEFON_NO_ECHO_FASTPATH") == nullptr);
            const float df2_expand_floor_8 = []() {
                if (const char* ef = std::getenv("NEFON_DF2_EXPAND_FLOOR_8"); ef && ef[0] != '\0') {
                    return std::max(0.0f, static_cast<float>(std::atof(ef)));
                }
                return 0.0f;
            }();
            const bool df2_greedy = (p.temperature <= 0.0f && !p.return_logprobs &&
                                     p.repeat_penalty == 1.0f && p.presence_penalty == 0.0f &&
                                     p.frequency_penalty == 0.0f);
            const bool df2_topk64 = (!df2_greedy && allow_batch_topk64 && !p.return_logprobs &&
                                     p.repeat_penalty == 1.0f && p.presence_penalty == 0.0f &&
                                     p.frequency_penalty == 0.0f && p.min_p <= 0.0f && p.top_k <= 64);
            const int rem_lim = as.limit - static_cast<int>(as.req->res.gen_ids.size());
            const int cur_solo_pos = engine_.slot_pos(solo_s);
            if ((df2_greedy || df2_topk64) && rem_lim > 1 &&
                cur_solo_pos + B_df2 <= engine_.max_seq_len()) {
                while (!engine_.can_allocate_tokens(max_verify_B + 16)) {
                    if (!evict_idle_slot_for_pages(solo_s, 0)) break;
                }
                if (engine_.can_allocate_tokens(B_df2)) {
                    ran_gear1_df2 = true;
                    // Give the active decoding stream decode_burst_cap steps per 256-tok prefill chunk
                    // during long cold companion prefills (maintaining >60% solo speed and low ITL p95),
                    // while staying at 1 step for short/warm companions so they enter Gear 2 rapidly.
                    const int df2_burst = long_prefill_pending ? decode_burst_cap : 1;
                    int64_t draft_block[32];
                    int32_t argmax_all[32];
                    for (int df_step = 0; df_step < df2_burst; ++df_step) {
                        if (df_step > 0 && queue_depth_.load(std::memory_order_relaxed) > 0) break;
                        if (!as.occupied || as.prefilling) break;
                        if (engine_.fixed_frame_enabled() &&
                            engine_.slot_pos(solo_s) + max_verify_B > engine_.fixed_frame_config().frame_cap()) {
                            engine_.compact_fixed_frame_slot(solo_s, max_verify_B);
                        }
                        const int base_pos = engine_.slot_pos(solo_s);
                        const int df2_base_pos = df2_pos_of(solo_s);
                        if (df2_base_pos + B_df2 > engine_.max_seq_len()) break;
                        if (static_cast<int>(as.req->res.gen_ids.size()) >= as.limit) break;
                        if (!engine_.can_allocate_tokens(B_df2)) {
                            if (!evict_idle_slot_for_pages(solo_s, 0) || !engine_.can_allocate_tokens(B_df2)) break;
                        }

                        const bool want_ngram_b32 = (max_ngram_B >= 32) &&
                                                    (df2_base_pos + 32 <= engine_.max_seq_len()) &&
                                                    engine_.can_allocate_tokens(32) &&
                                                    (!engine_.fixed_frame_enabled() ||
                                                     base_pos + 32 <= engine_.fixed_frame_config().frame_cap()) &&
                                                    (!engine_.use_kvarn_global() || ((base_pos & 127) + 32 < 128));
                        const bool kvarn_fits_16 = (!engine_.use_kvarn_global() || ((base_pos & 127) + 16 < 128));
                        const bool kvarn_fits_8  = (!engine_.use_kvarn_global() || ((base_pos & 127) + 8 < 128));
                        const bool want_tree_b32 = (max_tree_B >= 32) && want_ngram_b32;
                        const bool eff_cap_8 = adaptive_verify_b && !as.adaptive_b16 && (as.req->res.spec_steps > 0);
                        const int eff_max_tree_B = eff_cap_8 ? std::min(max_tree_B, 8) : max_tree_B;
                        const int tree_cap = (want_tree_b32 && !eff_cap_8) ? 32 : ((eff_max_tree_B >= 16 && kvarn_fits_16) ? 16 : 8);
                        const int ngram_B = std::min(B_df2, max_ngram_B);
                        const int ngram_min_avail = std::min(8, ngram_B);
                        int verify_B = std::min(B_df2, eff_max_tree_B);
                        bool ngram_hit = false;
                        bool echo_fp_hit = false;
                        if (use_df2_ngram) {
                            const int b32_req_len = as.ngram.has_streak() ? 8 : 12;
                            if (want_ngram_b32 && as.ngram.try_match_fastpath(as.next_tok, 32, draft_block, /*min_avail=*/16, b32_req_len)) {
                                ngram_hit = true;
                                verify_B = 32;
                            } else if (as.ngram.try_match_fastpath(as.next_tok, ngram_B, draft_block, ngram_min_avail, 4)) {
                                ngram_hit = true;
                                verify_B = ngram_B;
                            }
                        }
                        if (!ngram_hit && (use_echo_fastpath || draft_corpus_ || (use_df2_dyn_tree && dflash_->has_selector()))) {
                            if (as.planner_rid != as.req->rid && as.req->prompt_ids != nullptr) {
                                as.planner.reset_step_state();
                                as.planner.echo.follow(as.req->prompt_ids->data(), as.req->prompt_ids->size());
                                for (int64_t gt : as.req->res.gen_ids) as.planner.echo.push_token(gt);
                                if (dflash_ && dflash_->is_initialized()) {
                                    dflash_->update_session_hot_tokens(as.req->prompt_ids->data(), as.req->prompt_ids->size());
                                }
                                as.planner_rid = as.req->rid;
                                as.df2_ema_acc = 2.5;
                                as.df2_last_acc = 0;
                                as.adaptive_b16 = true;
                            }
                            if (use_echo_fastpath && as.planner_rid == as.req->rid) {
                                const int e_b32_req = as.planner.echo.has_fastpath_streak() ? 10 : 14;
                                if (want_ngram_b32 && as.planner.echo.try_history_fastpath(as.next_tok, 32, draft_block, /*min_avail=*/16, e_b32_req)) {
                                    ngram_hit = true;
                                    echo_fp_hit = true;
                                    verify_B = 32;
                                } else if (as.planner.echo.try_history_fastpath(as.next_tok, ngram_B, draft_block, ngram_min_avail, /*min_match=*/6)) {
                                    ngram_hit = true;
                                    echo_fp_hit = true;
                                    verify_B = ngram_B;
                                }
                            }
                            if (!ngram_hit && draft_corpus_) {
                                if (want_ngram_b32 && as.planner.echo.try_corpus_fastpath(as.next_tok, 32, draft_block, /*min_avail=*/16, /*min_match=*/12)) {
                                    ngram_hit = true;
                                    verify_B = 32;
                                } else if (as.planner.echo.try_corpus_fastpath(as.next_tok, ngram_B, draft_block, ngram_min_avail, /*min_match=*/6)) {
                                    ngram_hit = true;
                                    verify_B = ngram_B;
                                }
                            }
                        }
                        const bool can_tree = (B_df2 == 16) && !ngram_hit && use_df2_tree && (base_pos >= 64) &&
                                              (use_df2_dyn_tree && dflash_->has_selector() ? kvarn_fits_8 : kvarn_fits_16);
                        bool used_dyn_tree = false;
                        MuseDraftTree dyn_tree;
                        if (!ngram_hit) {
                            if (can_tree && use_df2_dyn_tree && dflash_->has_selector()) {
                                if (as.planner_rid != as.req->rid && as.req->prompt_ids != nullptr) {
                                    as.planner.echo.follow(as.req->prompt_ids->data(), as.req->prompt_ids->size());
                                    for (int64_t gt : as.req->res.gen_ids) as.planner.echo.push_token(gt);
                                    as.planner_rid = as.req->rid;
                                }
                                int32_t sel_ids[15 * 16];
                                float sel_lattice[15 * 256];
                                if (dflash_->draft_lattice_slot(solo_s, as.next_tok, df2_base_pos, sel_ids, sel_lattice, draft_block)) {
                                    int32_t dr_c0 = 0, dr_c1 = 0, dr_c2 = 0;
                                    float dr_p0 = 1.0f, dr_p1 = 0.0f;
                                    int64_t dr_b0[6] = {}, dr_b1[6] = {};
                                    const bool use_dr = (tree_cap >= 16) && kvarn_fits_16 &&
                                        as.planner.check_dual_root_fork(
                                            sel_ids, sel_lattice, engine_.config().logit_scale,
                                            df2_greedy ? 0.0 : static_cast<double>(p.temperature),
                                            dr_c0, dr_c1, dr_c2, dr_p0, dr_p1) &&
                                        dflash_->draft_dual_root_slot(solo_s, as.next_tok, dr_c0, dr_c1, df2_base_pos, dr_b0, dr_b1);
                                    if (use_dr) {
                                        dyn_tree = as.planner.build_dual_root_tree(as.next_tok, dr_c0, dr_c1, dr_c2, dr_b0, dr_b1);
                                    } else {
                                        dyn_tree = as.planner.build(
                                            as.next_tok, sel_ids, sel_lattice,
                                            engine_.config().logit_scale,
                                            df2_greedy ? 0.0 : static_cast<double>(p.temperature),
                                            tree_cap, as.req->rng_state,
                                            df2_expand_floor, df2_expand_floor_8);
                                    }
                                    const int nn = static_cast<int>(dyn_tree.nodes.size());
                                    verify_B = (nn <= 8) ? 8 : ((nn <= 16) ? 16 : 32);
                                    while (static_cast<int>(dyn_tree.nodes.size()) < verify_B) {
                                        MuseDraftTreeNode pad;
                                        pad.token = static_cast<int32_t>(as.next_tok);
                                        pad.parent = 0;
                                        pad.depth = 1;
                                        dyn_tree.nodes.push_back(std::move(pad));
                                    }
                                    uint32_t tree_masks[32] = {};
                                    int32_t tree_depths[32] = {};
                                    dyn_tree.fill_gpu_tables(tree_masks, tree_depths);
                                    for (int i = 0; i < verify_B; ++i) {
                                        draft_block[i] = static_cast<int64_t>(dyn_tree.nodes[static_cast<size_t>(i)].token);
                                    }
                                    engine_.set_dynamic_tree(tree_masks, tree_depths, verify_B);
                                    used_dyn_tree = true;
                                }
                            }
                            if (!used_dyn_tree) {
                                int64_t mtp1_tok = -1;
                                if (mtp1_ && mtp1_->is_initialized() && as.mtp_hidden_row >= 0 &&
                                    std::getenv("NEFON_DF2_USE_MTP1") != nullptr) {
                                    const float* h_ptr = engine_.hidden_buffer() +
                                        static_cast<size_t>(as.mtp_hidden_row) *
                                        static_cast<size_t>(engine_.config().hidden_size);
                                    mtp1_tok = mtp1_->predict_next(as.next_tok, h_ptr);
                                }
                                int64_t top2_04[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                                dflash_->draft_block_slot(solo_s, as.next_tok, df2_base_pos, draft_block, mtp1_tok,
                                                          can_tree ? top2_04 : nullptr);
                                if (use_df2_ngram) {
                                    (void)as.ngram.try_splice_tail(as.next_tok, B_df2, draft_block, /*min_avail=*/4);
                                }
                                if (can_tree) {
                                    draft_block[11] = (top2_04[1] >= 0) ? top2_04[1] : draft_block[1];
                                    draft_block[12] = (top2_04[9] >= 0) ? top2_04[9] : draft_block[5];
                                    draft_block[13] = (top2_04[5] >= 0) ? top2_04[5] : draft_block[3];
                                    draft_block[14] = (top2_04[3] >= 0) ? top2_04[3] : draft_block[2];
                                    draft_block[15] = (top2_04[7] >= 0) ? top2_04[7] : draft_block[4];
                                }
                            }
                        }

                        if (!used_dyn_tree) {
                            engine_.set_tree_mode(can_tree);
                        }
                        if (df2_topk64) {
                            engine_.verify_block_topk64(draft_block, verify_B, argmax_all,
                                                        batch_topk_ids.data(), batch_topk_vals.data(),
                                                        dflash_->taps_buffer(), solo_s);
                        } else {
                            engine_.verify_block(draft_block, verify_B, argmax_all, nullptr,
                                                 dflash_->taps_buffer(), solo_s);
                        }
                        engine_.set_tree_mode(false);

                        auto sample_row = [&](int row) -> int32_t {
                            if (df2_greedy) return argmax_all[row];
                            return sample_topk_candidates(
                                batch_topk_ids.data() + static_cast<size_t>(row) * 64ULL,
                                batch_topk_vals.data() + static_cast<size_t>(row) * 64ULL,
                                64, p.temperature, p.top_p, p.top_k, as.req->rng_state);
                        };

                        int k_acc = 1;
                        int accepted_slots[32] = {0};
                        int64_t accepted_toks[32] = {draft_block[0]};
                        int64_t bonus_tok = 0;

                        if (used_dyn_tree) {
                            int at = 0;
                            while (true) {
                                int32_t chosen = 0;
                                if (df2_greedy) {
                                    chosen = argmax_all[at];
                                } else {
                                    const auto dist = build_topk_distribution(
                                        batch_topk_ids.data() + static_cast<size_t>(at) * 64ULL,
                                        batch_topk_vals.data() + static_cast<size_t>(at) * 64ULL,
                                        64, p.temperature, p.top_p, p.top_k);
                                    chosen = as.planner.choose_stochastic(dyn_tree, at, dist, as.req->rng_state);
                                }
                                const int nxt = (k_acc < verify_B) ? dyn_tree.find_child(at, chosen) : -1;
                                if (nxt >= 0) {
                                    accepted_slots[k_acc] = nxt;
                                    accepted_toks[k_acc] = chosen;
                                    ++k_acc;
                                    at = nxt;
                                } else {
                                    bonus_tok = chosen;
                                    break;
                                }
                            }
                        } else if (can_tree) {
                            const int32_t t0 = sample_row(0);
                            if (t0 == draft_block[1]) {
                                accepted_slots[k_acc] = 1;
                                accepted_toks[k_acc] = t0;
                                ++k_acc;
                                const int32_t t1 = sample_row(1);
                                if (t1 == draft_block[2]) {
                                    accepted_slots[k_acc] = 2;
                                    accepted_toks[k_acc] = t1;
                                    ++k_acc;
                                    for (int j = 2; j <= 9; ++j) {
                                        const int32_t tj = sample_row(j);
                                        if (tj == draft_block[j + 1]) {
                                            accepted_slots[k_acc] = j + 1;
                                            accepted_toks[k_acc] = tj;
                                            ++k_acc;
                                            if (j == 9) bonus_tok = sample_row(10);
                                        } else if (j == 2 && tj == draft_block[13]) {
                                            accepted_slots[k_acc] = 13;
                                            accepted_toks[k_acc] = tj;
                                            ++k_acc;
                                            bonus_tok = sample_row(13);
                                            break;
                                        } else if (j == 3 && tj == draft_block[15]) {
                                            accepted_slots[k_acc] = 15;
                                            accepted_toks[k_acc] = tj;
                                            ++k_acc;
                                            bonus_tok = sample_row(15);
                                            break;
                                        } else if (j == 4 && tj == draft_block[12]) {
                                            accepted_slots[k_acc] = 12;
                                            accepted_toks[k_acc] = tj;
                                            ++k_acc;
                                            bonus_tok = sample_row(12);
                                            break;
                                        } else {
                                            bonus_tok = tj;
                                            break;
                                        }
                                    }
                                } else if (t1 == draft_block[14]) {
                                    accepted_slots[k_acc] = 14;
                                    accepted_toks[k_acc] = t1;
                                    ++k_acc;
                                    bonus_tok = sample_row(14);
                                } else {
                                    bonus_tok = t1;
                                }
                            } else if (t0 == draft_block[11]) {
                                accepted_slots[k_acc] = 11;
                                accepted_toks[k_acc] = t0;
                                ++k_acc;
                                bonus_tok = sample_row(11);
                            } else {
                                bonus_tok = t0;
                            }
                        } else {
                            for (int j = 0; j < verify_B - 1; ++j) {
                                const int32_t tj = sample_row(j);
                                if (tj == draft_block[j + 1]) {
                                    accepted_slots[k_acc] = j + 1;
                                    accepted_toks[k_acc] = tj;
                                    ++k_acc;
                                    if (j == verify_B - 2) bonus_tok = sample_row(verify_B - 1);
                                } else {
                                    bonus_tok = tj;
                                    break;
                                }
                            }
                        }

                        // draft_block[0] (as.next_tok) was already emitted previously; emit accepted_toks[1..k_acc-1]
                        // while deferring finish_slot / think_switch until KV rewind + DFlash-2 accept_context complete.
                        int emitted = 1;
                        if (use_df2_ngram || allow_batch_spec) as.ngram.push_token(accepted_toks[0]);
                        if (as.planner_rid == as.req->rid) as.planner.echo.push_token(accepted_toks[0]);
                        bool stopped = false;
                        bool want_think_switch = false;
                        std::string stop_reason;
                        std::string stop_seq;
                        bool stop_aborted = false;
                        for (int i = 1; i < k_acc; ++i) {
                            const int64_t tok = accepted_toks[i];
                            if (tok_.is_stop_token(tok)) {
                                if (in_reasoning_channel(as) &&
                                    static_cast<int>(as.req->res.gen_ids.size()) + 64 < as.limit) {
                                    want_think_switch = true;
                                } else {
                                    stopped = true;
                                    stop_reason = "stop";
                                }
                                break;
                            }
                            as.req->res.gen_ids.push_back(tok);
                            active_output_tokens_.fetch_add(1, std::memory_order_relaxed);
                            as.generated_text += tok_.decode_one(tok, false);
                            if (use_df2_ngram || allow_batch_spec) as.ngram.push_token(tok);
                            if (as.planner_rid == as.req->rid) as.planner.echo.push_token(tok);
                            ++emitted;
                            bool hit_seq = false;
                            for (const auto& st : as.req->params->stop_sequences) {
                                if (!st.empty() && as.generated_text.size() >= st.size() &&
                                    as.generated_text.compare(as.generated_text.size() - st.size(), st.size(), st) == 0) {
                                    stopped = true;
                                    stop_reason = "stop";
                                    stop_seq = st;
                                    hit_seq = true;
                                    break;
                                }
                            }
                            if (hit_seq) break;
                            if (as.req->on_token && !as.req->on_token(tok)) {
                                stopped = true;
                                stop_reason = "abort";
                                stop_aborted = true;
                                break;
                            }
                            if (static_cast<int>(as.req->res.gen_ids.size()) >= as.limit) {
                                stopped = true;
                                stop_reason = "length";
                                break;
                            }
                            if (p.think_budget > 0 && in_reasoning_channel(as) &&
                                static_cast<int>(as.req->res.gen_ids.size()) >= p.think_budget) {
                                want_think_switch = true;
                                break;
                            }
                            if (has_repeat_loop(as.req->res.gen_ids)) {
                                const bool in_r = in_reasoning_channel(as);
                                std::fprintf(stderr,
                                    "[MuseGlimmerHttpServer] repeat-loop breaker triggered (solo_df2 slot=%d gen=%zu in_reasoning=%d)\n",
                                    solo_s, as.req->res.gen_ids.size(), in_r ? 1 : 0);
                                if (in_r) {
                                    want_think_switch = true;
                                } else {
                                    stopped = true;
                                    stop_reason = "stop";
                                }
                                break;
                            }
                        }

                        if (can_tree && std::getenv("NEFON_DF2_TREE_STATS") != nullptr) {
                            static uint64_t ts_steps = 0, ts_main = 0, ts_s11 = 0, ts_s12 = 0, ts_s13 = 0, ts_s14 = 0, ts_s15 = 0;
                            ++ts_steps;
                            const int last_sl = (k_acc > 1) ? accepted_slots[k_acc - 1] : 0;
                            if (last_sl == 11) ++ts_s11;
                            else if (last_sl == 12) ++ts_s12;
                            else if (last_sl == 13) ++ts_s13;
                            else if (last_sl == 14) ++ts_s14;
                            else if (last_sl == 15) ++ts_s15;
                            else ++ts_main;
                            if ((ts_steps % 50) == 0) {
                                std::fprintf(stderr,
                                    "[DF2TreeStats] steps=%llu main=%llu s11=%llu s12=%llu s13=%llu s14=%llu s15=%llu (slot=%d)\n",
                                    static_cast<unsigned long long>(ts_steps),
                                    static_cast<unsigned long long>(ts_main),
                                    static_cast<unsigned long long>(ts_s11),
                                    static_cast<unsigned long long>(ts_s12),
                                    static_cast<unsigned long long>(ts_s13),
                                    static_cast<unsigned long long>(ts_s14),
                                    static_cast<unsigned long long>(ts_s15),
                                    solo_s);
                            }
                        }

                        k_acc = emitted;
                        if (can_tree) {
                            engine_.commit_tree_slots(base_pos, accepted_slots, k_acc, accepted_toks,
                                                      dflash_->taps_buffer(), verify_B, solo_s);
                        }
                        engine_.rewind_slot_to(solo_s, base_pos + k_acc);
                        dflash_->accept_context_slot(solo_s, df2_base_pos, k_acc, dflash_->taps_buffer(), verify_B, 0);
                        as.mtp_hidden_row = can_tree ? accepted_slots[k_acc - 1] : (k_acc - 1);
                        if (used_dyn_tree) as.planner.note_step_acceptance(k_acc);
                        {
                            const int acc_draft = std::max(0, k_acc - 1);
                            as.df2_last_acc = acc_draft;
                            as.df2_ema_acc = 0.75 * as.df2_ema_acc + 0.25 * double(acc_draft);
                            if (acc_draft >= 6) as.adaptive_b16 = true;
                            else if (acc_draft <= 4) as.adaptive_b16 = false;
                        }
                        as.planner.target_cache.observe_step(
                            accepted_toks, k_acc, stopped ? -1 : bonus_tok,
                            as.planner.echo.tail_at(k_acc + 1), as.planner.echo.tail_at(k_acc));
                        if (echo_fp_hit) as.planner.echo.note_fastpath_result(k_acc);
                        else as.planner.echo.note_non_fastpath();
                        if (ngram_hit && !echo_fp_hit) as.ngram.note_fastpath_result(k_acc);
                        else as.ngram.note_non_fastpath();
                        ++as.req->res.spec_steps;
                        as.req->res.spec_accepted += static_cast<uint64_t>(k_acc - 1);

                        if (stopped) {
                            finish_slot(solo_s, stop_reason, stop_seq, stop_aborted);
                            break;
                        }
                        if (want_think_switch) {
                            if (trigger_think_switch(solo_s) == 1) break;
                            continue;
                        }
                        const int emit_st = try_emit(solo_s, bonus_tok);
                        if (emit_st == 0) {
                            as.next_tok = bonus_tok;
                        } else if (emit_st == 1) {
                            break;
                        }
                    }
                }
            }
        }
        if (ran_gear1_df2) continue;

        // Gear 2 (Multi-Slot Batched Decode + Multi-Slot DFlash-2):
        // Dynamically partitions the M <= 16 verify budget across active decoding slots
        // (e.g., B=2 -> 2x8, B=3 -> 3x5, B=4 -> 4x4, B=5..8 -> 5x3..8x2) in ONE batched
        // DFlash-2 draft pass + ONE batched_verify_step + ONE accept_context_batched pass!
        const int burst = long_prefill_pending ? decode_burst_cap : 1;
        for (int step_i = 0; step_i < burst; ++step_i) {
            if (step_i > 0 && queue_depth_.load(std::memory_order_relaxed) > 0) break;
            std::vector<int> b_slots;
            std::vector<int64_t> b_toks;
            bool all_greedy = true;
            bool can_topk64 = allow_batch_topk64;
            for (int s = 0; s < max_slots; ++s) {
                const auto& as = slots[static_cast<size_t>(s)];
                if (!as.occupied || as.prefilling) continue;
                b_slots.push_back(s);
                b_toks.push_back(as.next_tok);
                const auto& p = *as.req->params;
                const bool slot_greedy = (p.temperature <= 0.0f && !p.return_logprobs &&
                                          p.repeat_penalty == 1.0f && p.presence_penalty == 0.0f &&
                                          p.frequency_penalty == 0.0f);
                if (!slot_greedy) {
                    all_greedy = false;
                    if (p.return_logprobs || p.repeat_penalty != 1.0f ||
                        p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f ||
                        p.min_p > 0.0f || p.top_k > 64) {
                        can_topk64 = false;
                    }
                }
            }
            const int B = static_cast<int>(b_slots.size());
            if (B == 0) break;

            // Multi-slot speculative verification (M <= 16): Multi-Slot DFlash-2 + N-gram + optional MTP-1.
            bool any_kvarn_bdy = false;
            if (engine_.use_kvarn_global()) {
                for (int i = 0; i < B; ++i) {
                    if ((engine_.slot_pos(b_slots[static_cast<size_t>(i)]) & 127) == 127) {
                        any_kvarn_bdy = true;
                        break;
                    }
                }
            }
            const bool can_spec_step = allow_batch_spec && (all_greedy || can_topk64) &&
                                       (B <= 15) && !any_kvarn_bdy;
            if (can_spec_step) {
                int v_slots[16];
                int v_pos[16];
                int64_t v_toks[16];
                int slice_off[16];
                int slice_len[16];
                int slot_base_pos[16];
                int slot_df2_base_pos[16];
                int slot_max_k[16];
                int64_t slot_dbuf[16][16];
                int slot_k[16];

                // Compute per-slot max_k and identify synced DFlash-2 slots eligible for batched drafting.
                int df2_idx[16];
                int df2_s_arr[16];
                int64_t df2_a_arr[16];
                int df2_p_arr[16];
                int n_df2_cand = 0;
                for (int i = 0; i < B; ++i) {
                    const int s = b_slots[static_cast<size_t>(i)];
                    auto& as = slots[static_cast<size_t>(s)];
                    if (engine_.fixed_frame_enabled() &&
                        engine_.slot_pos(s) + 16 > engine_.fixed_frame_config().frame_cap()) {
                        engine_.compact_fixed_frame_slot(s, 16);
                    }
                    const int sp = engine_.slot_pos(s);
                    const int df2_sp = df2_pos_of(s);
                    slot_base_pos[i] = sp;
                    slot_df2_base_pos[i] = df2_sp;
                    int mk = 16;
                    if (engine_.use_kvarn_global()) {
                        mk = std::min(mk, 127 - (sp & 127));
                    }
                    if (engine_.fixed_frame_enabled()) {
                        mk = std::min(mk, std::max(1, engine_.fixed_frame_config().frame_cap() - sp));
                    }
                    const int rem_seq = engine_.max_seq_len() - df2_sp - 1;
                    const int rem_lim = as.limit - static_cast<int>(as.req->res.gen_ids.size());
                    mk = std::max(1, std::min({mk, rem_seq, rem_lim + 1}));
                    slot_max_k[i] = mk;
                    slot_k[i] = 1;
                    slot_dbuf[i][0] = as.next_tok;
                    if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)] && mk >= 2 &&
                        n_df2_cand < df2_max_slots) {
                        df2_idx[n_df2_cand]   = i;
                        df2_s_arr[n_df2_cand] = s;
                        df2_a_arr[n_df2_cand] = as.next_tok;
                        df2_p_arr[n_df2_cand] = df2_sp;
                        ++n_df2_cand;
                    }
                }

                // Single-pass Multi-Slot DFlash-2 drafting across all synced slots (B <= 8 -> K_draft >= 2)!
                const int K_df2_draft = (n_df2_cand > 0 && B <= 8)
                                            ? std::min((16 - (B - n_df2_cand)) / n_df2_cand, 8)
                                            : 0;
                if (K_df2_draft >= 2 && n_df2_cand * K_df2_draft <= dflash_->block_size()) {
                    // Check for high-confidence N-gram fastpath on any candidate first; only invoke DF2 for the rest.
                    int df2_run_idx[16], df2_run_s[16], df2_run_p[16];
                    int64_t df2_run_a[16];
                    int n_df2_run = 0;
                    for (int d = 0; d < n_df2_cand; ++d) {
                        const int i = df2_idx[d];
                        const int s = b_slots[static_cast<size_t>(i)];
                        auto& as = slots[static_cast<size_t>(s)];
                        const int want_k = std::min(K_df2_draft, slot_max_k[i]);
                        int64_t ng_buf[16];
                        if (use_df2_ngram && want_k >= 4 &&
                            as.ngram.try_match_fastpath(as.next_tok, want_k, ng_buf, /*min_avail=*/std::min(want_k, 6))) {
                            for (int j = 0; j < want_k; ++j) slot_dbuf[i][j] = ng_buf[j];
                            slot_k[i] = want_k;
                        } else {
                            df2_run_idx[n_df2_run] = i;
                            df2_run_s[n_df2_run]   = df2_s_arr[d];
                            df2_run_a[n_df2_run]   = df2_a_arr[d];
                            df2_run_p[n_df2_run]   = df2_p_arr[d];
                            ++n_df2_run;
                        }
                    }
                    if (n_df2_run > 0) {
                        int64_t df2_blocks[32];
                        dflash_->draft_batched(df2_run_s, df2_run_a, df2_run_p, n_df2_run, K_df2_draft, df2_blocks);
                        for (int d = 0; d < n_df2_run; ++d) {
                            const int i = df2_run_idx[d];
                            const int s = b_slots[static_cast<size_t>(i)];
                            auto& as = slots[static_cast<size_t>(s)];
                            const int take_k = std::min(K_df2_draft, slot_max_k[i]);
                            for (int j = 0; j < take_k; ++j) {
                                slot_dbuf[i][j] = df2_blocks[d * K_df2_draft + j];
                            }
                            if (use_df2_ngram && take_k >= 4) {
                                (void)as.ngram.try_splice_tail(as.next_tok, take_k, slot_dbuf[i], /*min_avail=*/4);
                            }
                            slot_k[i] = take_k;
                        }
                    }
                }

                // Pack all slices into M <= 16, filling any remaining budget on non-DF2 slots via N-gram / MTP-1.
                int used_M = 0;
                for (int i = 0; i < B; ++i) used_M += slot_k[i];
                int extra_budget = std::max(0, 16 - used_M);
                int total_M = 0;
                for (int i = 0; i < B; ++i) {
                    const int s = b_slots[static_cast<size_t>(i)];
                    auto& as = slots[static_cast<size_t>(s)];
                    if (slot_k[i] == 1 && extra_budget > 0 && slot_max_k[i] >= 2) {
                        const int mk = std::min(slot_max_k[i], 1 + std::min(extra_budget, 7));
                        int64_t dbuf[8];
                        int k = as.ngram.try_match_k(as.next_tok, mk, dbuf, /*min_avail=*/2);
                        if (k == 1) {
                            dbuf[0] = as.next_tok;
                            if (mtp1_ && mtp1_->is_initialized() && as.mtp_hidden_row >= 0 && mk >= 2) {
                                const float* h_ptr = engine_.hidden_buffer() +
                                    static_cast<size_t>(as.mtp_hidden_row) * static_cast<size_t>(engine_.config().hidden_size);
                                const int64_t mtp_tok = mtp1_->predict_next(as.next_tok, h_ptr);
                                if (mtp_tok >= 0 && mtp_tok < vocab_size) {
                                    dbuf[1] = mtp_tok;
                                    k = 2;
                                }
                            }
                        }
                        for (int j = 0; j < k; ++j) slot_dbuf[i][j] = dbuf[j];
                        slot_k[i] = k;
                        extra_budget -= (k - 1);
                    }
                    slice_off[i] = total_M;
                    slice_len[i] = slot_k[i];
                    for (int j = 0; j < slot_k[i]; ++j) {
                        v_slots[total_M] = s;
                        v_pos[total_M]   = slot_base_pos[i] + j;
                        v_toks[total_M]  = slot_dbuf[i][j];
                        ++total_M;
                    }
                }

                if (total_M > B) {
                    int32_t out_argmax[16] = {};
                    const bool use_topk = (!all_greedy && can_topk64);
                    bool any_df2_taps = false;
                    for (int i = 0; i < B; ++i) {
                        const int s = b_slots[static_cast<size_t>(i)];
                        if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)]) {
                            any_df2_taps = true;
                            break;
                        }
                    }
                    engine_.batched_verify_step(
                        v_slots, v_pos, v_toks, total_M, out_argmax,
                        use_topk ? batch_topk_ids.data() : nullptr,
                        use_topk ? batch_topk_vals.data() : nullptr,
                        any_df2_taps ? dflash_->taps_buffer() : nullptr);

                    struct DeferredAction {
                        bool stopped = false;
                        bool want_think_switch = false;
                        bool stop_aborted = false;
                        std::string stop_reason;
                        std::string stop_seq;
                        int32_t next_out = 0;
                    };
                    DeferredAction actions[16];
                    int acc_slots[16], acc_pos[16], acc_rows[16];
                    int total_acc = 0;

                    for (int i = 0; i < B; ++i) {
                        const int s = b_slots[static_cast<size_t>(i)];
                        auto& as = slots[static_cast<size_t>(s)];
                        const auto& p = *as.req->params;
                        const int off = slice_off[i];
                        const int k = slice_len[i];
                        int k_acc = 1;
                        int32_t next_out = out_argmax[off];
                        auto& act = actions[i];

                        for (int j = 0; j < k; ++j) {
                            const int row = off + j;
                            if (j + 1 < k) {
                                const int64_t draft_next = v_toks[row + 1];
                                bool accepted = false;
                                int32_t chosen = out_argmax[row];
                                if (!use_topk || p.temperature <= 0.0f) {
                                    accepted = (out_argmax[row] == draft_next);
                                } else {
                                    auto vr = verify_topk_draft_token(
                                        batch_topk_ids.data() + static_cast<size_t>(row) * 64ULL,
                                        batch_topk_vals.data() + static_cast<size_t>(row) * 64ULL,
                                        64, p.temperature, p.top_p, p.top_k, draft_next, as.req->rng_state);
                                    accepted = vr.first;
                                    chosen = vr.second;
                                }
                                if (accepted) {
                                    if (tok_.is_stop_token(draft_next)) {
                                        if (in_reasoning_channel(as) &&
                                            static_cast<int>(as.req->res.gen_ids.size()) + 64 < as.limit) {
                                            act.want_think_switch = true;
                                        } else {
                                            act.stopped = true;
                                            act.stop_reason = "stop";
                                        }
                                        break;
                                    }
                                    as.req->res.gen_ids.push_back(draft_next);
                                    active_output_tokens_.fetch_add(1, std::memory_order_relaxed);
                                    as.generated_text += tok_.decode_one(draft_next, false);
                                    ++k_acc;
                                    bool hit_seq = false;
                                    for (const auto& st : p.stop_sequences) {
                                        if (!st.empty() && as.generated_text.size() >= st.size() &&
                                            as.generated_text.compare(as.generated_text.size() - st.size(), st.size(), st) == 0) {
                                            act.stopped = true;
                                            act.stop_reason = "stop";
                                            act.stop_seq = st;
                                            hit_seq = true;
                                            break;
                                        }
                                    }
                                    if (hit_seq) break;
                                    if (as.req->on_token && !as.req->on_token(draft_next)) {
                                        act.stopped = true;
                                        act.stop_reason = "abort";
                                        act.stop_aborted = true;
                                        break;
                                    }
                                    if (static_cast<int>(as.req->res.gen_ids.size()) >= as.limit) {
                                        act.stopped = true;
                                        act.stop_reason = "length";
                                        break;
                                    }
                                    if (p.think_budget > 0 && in_reasoning_channel(as) &&
                                        static_cast<int>(as.req->res.gen_ids.size()) >= p.think_budget) {
                                        act.want_think_switch = true;
                                        break;
                                    }
                                    if (has_repeat_loop(as.req->res.gen_ids)) {
                                        if (in_reasoning_channel(as)) {
                                            act.want_think_switch = true;
                                        } else {
                                            act.stopped = true;
                                            act.stop_reason = "stop";
                                        }
                                        break;
                                    }
                                    continue;
                                }
                                next_out = chosen;
                                break;
                            } else {
                                if (!use_topk || p.temperature <= 0.0f) {
                                    next_out = out_argmax[row];
                                } else {
                                    next_out = sample_topk_candidates(
                                        batch_topk_ids.data() + static_cast<size_t>(row) * 64ULL,
                                        batch_topk_vals.data() + static_cast<size_t>(row) * 64ULL,
                                        64, p.temperature, p.top_p, p.top_k, as.req->rng_state);
                                }
                            }
                        }

                        act.next_out = next_out;
                        engine_.commit_slot_tokens(s, v_toks + off, k_acc);
                        if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)]) {
                            for (int cj = 0; cj < k_acc; ++cj) {
                                acc_slots[total_acc] = s;
                                acc_pos[total_acc]   = slot_df2_base_pos[i] + cj;
                                acc_rows[total_acc]  = off + cj;
                                ++total_acc;
                            }
                        }
                        for (int cj = 0; cj < k_acc; ++cj) {
                            as.ngram.push_token(v_toks[off + cj]);
                        }
                        as.mtp_hidden_row = off + k_acc - 1;
                        if (k > 1) {
                            as.ngram.note_fastpath_result(k_acc);
                            ++as.req->res.spec_steps;
                            as.req->res.spec_accepted += static_cast<uint64_t>(k_acc - 1);
                        } else {
                            ++as.req->res.m1_steps;
                        }
                    }

                    // Batch-sync ALL active DFlash-2 KV rings in ONE pass BEFORE any finish/think_switch.
                    if (total_acc > 0) {
                        dflash_->accept_context_batched(acc_slots, acc_pos, acc_rows, total_acc,
                                                        dflash_->taps_buffer(), total_M);
                    }

                    for (int i = 0; i < B; ++i) {
                        const int s = b_slots[static_cast<size_t>(i)];
                        auto& as = slots[static_cast<size_t>(s)];
                        const auto& act = actions[i];
                        if (act.stopped) {
                            finish_slot(s, act.stop_reason, act.stop_seq, act.stop_aborted);
                        } else if (act.want_think_switch) {
                            (void)trigger_think_switch(s);
                        } else if (try_emit(s, act.next_out) == 0) {
                            as.next_tok = act.next_out;
                        }
                    }
                    continue;
                }
            }

            std::vector<int32_t> out_toks(static_cast<size_t>(B));
            const bool use_topk = (!all_greedy && can_topk64 && B <= 16);
            bool any_dec_taps = false;
            int dec_base_pos[32] = {};
            for (int i = 0; i < B; ++i) {
                const int s = b_slots[static_cast<size_t>(i)];
                dec_base_pos[i] = df2_pos_of(s);
                if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)]) {
                    any_dec_taps = true;
                }
            }
            if (use_topk) {
                engine_.batched_decode_step_topk64(b_slots.data(), b_toks.data(), B, out_toks.data(),
                                                   batch_topk_ids.data(), batch_topk_vals.data(),
                                                   any_dec_taps ? dflash_->taps_buffer() : nullptr);
            } else {
                engine_.batched_decode_step(b_slots.data(), b_toks.data(), B, out_toks.data(),
                                            all_greedy ? nullptr : logits_batch.data(),
                                            any_dec_taps ? dflash_->taps_buffer() : nullptr);
            }
            if (any_dec_taps) {
                int acc_slots[32], acc_pos[32], acc_rows[32];
                int total_acc = 0;
                for (int i = 0; i < B; ++i) {
                    const int s = b_slots[static_cast<size_t>(i)];
                    if (can_df2_slot(s) && slot_df2_synced[static_cast<size_t>(s)]) {
                        acc_slots[total_acc] = s;
                        acc_pos[total_acc]   = dec_base_pos[i];
                        acc_rows[total_acc]  = i;
                        ++total_acc;
                    }
                }
                if (total_acc > 0) {
                    dflash_->accept_context_batched(acc_slots, acc_pos, acc_rows, total_acc,
                                                    dflash_->taps_buffer(), B);
                }
            }
            for (int i = 0; i < B; ++i) {
                const int s = b_slots[static_cast<size_t>(i)];
                auto& as = slots[static_cast<size_t>(s)];
                const auto& p = *as.req->params;
                int32_t tok = out_toks[static_cast<size_t>(i)];
                TokenLogprobEntry step_lp;
                bool has_step_lp = false;
                if (use_topk && p.temperature > 0.0f) {
                    tok = sample_topk_candidates(
                        batch_topk_ids.data() + static_cast<size_t>(i) * 64ULL,
                        batch_topk_vals.data() + static_cast<size_t>(i) * 64ULL,
                        64, p.temperature, p.top_p, p.top_k, as.req->rng_state);
                } else if (!all_greedy && !use_topk &&
                           (p.temperature > 0.0f || p.return_logprobs || p.repeat_penalty != 1.0f ||
                            p.presence_penalty != 0.0f || p.frequency_penalty != 0.0f)) {
                    tok = sample_logits(logits_batch.data() + static_cast<size_t>(i) * static_cast<size_t>(vocab_size),
                                        vocab_size, p.temperature, p.top_p, p.top_k, as.req->rng_state,
                                        p.min_p, p.repeat_penalty, p.presence_penalty, p.frequency_penalty,
                                        &as.req->res.gen_ids,
                                        p.return_logprobs ? &step_lp : nullptr, p.top_logprobs);
                    has_step_lp = p.return_logprobs;
                }
                if (allow_batch_spec) {
                    as.ngram.push_token(b_toks[static_cast<size_t>(i)]);
                }
                as.mtp_hidden_row = i;
                ++as.req->res.m1_steps;
                if (has_step_lp) {
                    as.req->res.token_logprobs.push_back(std::move(step_lp));
                }
                if (try_emit(s, tok) == 0) {
                    as.next_tok = tok;
                }
            }
        }
    }
}

int32_t sample_topk_candidates(
    const int32_t* ids,
    const float* vals,
    int K,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state)
{
    if (K <= 0) return 0;
    if (temperature <= 0.0f || K == 1) return ids[0];
    const int n = std::min(64, (top_k > 0 && top_k < K) ? top_k : K);
    const float inv_t = 1.0f / temperature;
    const float max_v = vals[0];
    float probs[64];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float p = std::exp((vals[i] - max_v) * inv_t);
        probs[i] = p;
        sum += p;
    }
    if (sum <= 0.0f) return ids[0];
    const float inv_sum = 1.0f / sum;
    int active = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < n; ++i) {
            cum += probs[i] * inv_sum;
            if (cum >= top_p) {
                active = i + 1;
                break;
            }
        }
    }
    float sub_sum = 0.0f;
    for (int i = 0; i < active; ++i) sub_sum += probs[i];
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = static_cast<float>((rng_state >> 11) * (1.0 / 9007199254740992.0)) * sub_sum;
    float acc = 0.0f;
    for (int i = 0; i < active; ++i) {
        acc += probs[i];
        if (acc >= u) return ids[i];
    }
    return ids[active - 1];
}

int32_t MuseGlimmerHttpServer::sample_logits(
    const float* logits,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state,
    float min_p,
    float repeat_penalty,
    float presence_penalty,
    float frequency_penalty,
    const std::vector<int64_t>* recent_tokens,
    TokenLogprobEntry* logprob_out,
    int top_logprobs) const
{
    std::vector<float> penalized;
    const float* src = logits;
    const bool use_penalties = (recent_tokens != nullptr && !recent_tokens->empty() &&
                                (repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f));
    if (use_penalties) {
        penalized.assign(logits, logits + vocab_size);
        std::unordered_map<int32_t, int> counts;
        const size_t start = (recent_tokens->size() > 256) ? (recent_tokens->size() - 256) : 0;
        for (size_t i = start; i < recent_tokens->size(); ++i) {
            const int32_t tid = static_cast<int32_t>((*recent_tokens)[i]);
            if (tid >= 0 && tid < vocab_size) ++counts[tid];
        }
        for (const auto& kv : counts) {
            float& l = penalized[static_cast<size_t>(kv.first)];
            if (repeat_penalty != 1.0f) {
                l = (l > 0.0f) ? (l / repeat_penalty) : (l * repeat_penalty);
            }
            if (presence_penalty != 0.0f) l -= presence_penalty;
            if (frequency_penalty != 0.0f) l -= frequency_penalty * float(kv.second);
        }
        src = penalized.data();
    }

    auto fill_logprob = [&](int32_t chosen, const std::vector<std::pair<float, int32_t>>& sorted_cand) {
        if (!logprob_out) return;
        float max_all = src[0];
        for (int i = 1; i < vocab_size; ++i) max_all = std::max(max_all, src[i]);
        double lse = 0.0;
        for (int i = 0; i < vocab_size; ++i) lse += std::exp(double(src[i] - max_all));
        const float log_z = max_all + static_cast<float>(std::log(lse));
        logprob_out->token_id = chosen;
        logprob_out->logprob = src[chosen] - log_z;
        logprob_out->top.clear();
        if (top_logprobs > 0) {
            const int nt = std::min<int>(top_logprobs, static_cast<int>(sorted_cand.size()));
            for (int i = 0; i < nt; ++i) {
                logprob_out->top.emplace_back(sorted_cand[static_cast<size_t>(i)].second,
                                              sorted_cand[static_cast<size_t>(i)].first - log_z);
            }
        }
    };

    if (temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = src[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (src[i] > best_v) {
                best_v = src[i];
                best = i;
            }
        }
        if (logprob_out) {
            std::vector<std::pair<float, int32_t>> topc;
            if (top_logprobs > 0) {
                topc.reserve(static_cast<size_t>(vocab_size));
                for (int i = 0; i < vocab_size; ++i) topc.emplace_back(src[i], i);
                const int nt = std::min(top_logprobs, vocab_size);
                std::partial_sort(topc.begin(), topc.begin() + nt, topc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                topc.resize(static_cast<size_t>(nt));
            }
            fill_logprob(best, topc);
        }
        return best;
    }

    const int k = (top_k > 0 && top_k < vocab_size) ? top_k : std::min(vocab_size, 256);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        cand.emplace_back(src[i], i);
    }
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(k));

    const float inv_t = 1.0f / temperature;
    const float max_l = cand[0].first;
    std::vector<float> probs(static_cast<size_t>(k));
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const float p = std::exp((cand[static_cast<size_t>(i)].first - max_l) * inv_t);
        probs[static_cast<size_t>(i)] = p;
        sum += p;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    const float p_thresh = (min_p > 0.0f && min_p < 1.0f) ? (min_p * probs[0] * static_cast<float>(inv_sum)) : 0.0f;
    double cum = 0.0;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        probs[static_cast<size_t>(i)] *= static_cast<float>(inv_sum);
        if (p_thresh > 0.0f && i > 0 && probs[static_cast<size_t>(i)] < p_thresh) {
            keep = i;
            break;
        }
        cum += probs[static_cast<size_t>(i)];
        if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) {
            keep = i + 1;
            break;
        }
    }

    double sub_sum = 0.0;
    for (int i = 0; i < keep; ++i) sub_sum += probs[static_cast<size_t>(i)];
    const double u = (double(xorshift64(rng_state) >> 11) / double(1ULL << 53)) * sub_sum;
    double acc = 0.0;
    int32_t chosen = cand[0].second;
    for (int i = 0; i < keep; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (acc >= u) {
            chosen = cand[static_cast<size_t>(i)].second;
            break;
        }
    }
    if (logprob_out) fill_logprob(chosen, cand);
    return chosen;
}

static std::string resolve_session_id(const httplib::Request& req, const nlohmann::json& body) {
    std::string sid = req.get_header_value("X-Nefon-Session-Id");
    if (sid.empty()) sid = req.get_header_value("X-Session-Id");
    if (sid.empty() && body.contains("session_id") && body["session_id"].is_string()) {
        sid = body["session_id"].get<std::string>();
    }
    if (sid.empty() && body.contains("user") && body["user"].is_string()) {
        sid = body["user"].get<std::string>();
    }
    return sid.empty() ? std::string("default") : sid;
}

struct SseStreamBridge {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> chunks;
    bool done = false;
    std::atomic<bool> aborted{false};
    std::atomic<bool> started{false};

    void push(std::string frame) {
        if (frame.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            chunks.push_back(std::move(frame));
        }
        cv.notify_one();
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            done = true;
        }
        cv.notify_one();
    }
};

static bool drain_sse_bridge(
    httplib::DataSink& sink,
    SseStreamBridge& bridge,
    const char* pre_start_ping,
    const char* active_ping,
    int64_t ping_interval_ms = 2000)
{
    auto last_write = std::chrono::steady_clock::now();
    const auto ping_interval = std::chrono::milliseconds(ping_interval_ms);

    while (!bridge.aborted.load(std::memory_order_acquire)) {
        std::string batch;
        bool need_ping = false;
        {
            std::unique_lock<std::mutex> lk(bridge.mtx);
            if (bridge.chunks.empty() && !bridge.done) {
                bridge.cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return !bridge.chunks.empty() || bridge.done ||
                           bridge.aborted.load(std::memory_order_acquire);
                });
            }
            if (!bridge.chunks.empty()) {
                while (!bridge.chunks.empty()) {
                    batch += bridge.chunks.front();
                    bridge.chunks.pop_front();
                }
            } else if (bridge.done) {
                break;
            } else if (!sink.is_writable()) {
                bridge.aborted.store(true, std::memory_order_release);
                break;
            } else if (std::chrono::steady_clock::now() - last_write >= ping_interval) {
                need_ping = true;
            }
        }
        if (!batch.empty()) {
            if (!sink.write(batch.data(), batch.size())) {
                bridge.aborted.store(true, std::memory_order_release);
                break;
            }
            last_write = std::chrono::steady_clock::now();
        } else if (need_ping) {
            const char* ping = bridge.started.load(std::memory_order_acquire) ? active_ping : pre_start_ping;
            const size_t ping_len = std::char_traits<char>::length(ping);
            if (!sink.write(ping, ping_len)) {
                bridge.aborted.store(true, std::memory_order_release);
                break;
            }
            last_write = std::chrono::steady_clock::now();
        }
    }
    return !bridge.aborted.load(std::memory_order_acquire);
}

MuseGlimmerGenResult MuseGlimmerHttpServer::run_generation(
    uint64_t rid,
    const std::vector<int64_t>& prompt_ids,
    const MuseGlimmerGenParams& params,
    uint64_t& rng_state,
    const std::function<bool(int64_t)>& on_token,
    bool allow_batch,
    const std::function<bool()>& should_abort,
    const std::string& session_id,
    const std::vector<VisualEmbedSpan>& visual_spans)
{
    if (allow_batch && engine_.max_batch_slots() > 1) {
        return run_batched_generation(rid, prompt_ids, params, rng_state, on_token, should_abort, session_id, visual_spans);
    }
    struct QueueGuard {
        std::atomic<uint64_t>& q;
        bool armed = true;
        explicit QueueGuard(std::atomic<uint64_t>& q_) : q(q_) { q.fetch_add(1, std::memory_order_relaxed); }
        void disarm() { if (armed) { q.fetch_sub(1, std::memory_order_relaxed); armed = false; } }
        ~QueueGuard() { disarm(); }
    } q_guard(queue_depth_);
    std::lock_guard<std::mutex> lk(gen_mtx_);
    q_guard.disarm();
    const std::string eff_sid = session_id.empty() ? std::string("default") : session_id;
    {
        std::lock_guard<std::mutex> slk(stats_mtx_);
        active_session_id_ = eff_sid;
    }
    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    cudaSetDevice(engine_.device_id());

    MuseGlimmerGenResult res;
    if (prompt_ids.empty()) {
        res.finish_reason = "stop";
        return res;
    }

    const bool use_eagle3 = (eagle3_ != nullptr && eagle3_->is_initialized());
    const bool use_df2 = !use_eagle3 && (dflash_ != nullptr && dflash_->is_initialized());
    const bool use_spec = use_eagle3 || use_df2;
    const size_t prev_hist_size = engine_.history_ids().size();

    auto compute_lcp_for_engine = [&](size_t& out_raw_lcp, bool& out_swa_clamped, bool& out_photon_cleared) -> size_t {
        const auto& hist = engine_.history_ids();
        size_t lcp = 0;
        const size_t max_lcp = std::min(hist.size(), prompt_ids.size());
        while (lcp < max_lcp && hist[lcp] == prompt_ids[lcp]) {
            ++lcp;
        }
        out_raw_lcp = lcp;
        // Keep at least 1 token to prefill so we obtain logits for the final prompt token.
        if (lcp == prompt_ids.size() && lcp > 0) {
            --lcp;
        }
        // If PHOTON is enabled and prompt is large, avoid tiny prefix hits (< 512) so PHOTON compresses cleanly from 0.
        out_photon_cleared = false;
        if (engine_.photon_enabled() &&
            static_cast<int>(prompt_ids.size()) >= engine_.photon_min_tokens() &&
            lcp < 512) {
            if (lcp > 0) out_photon_cleared = true;
            lcp = 0;
        }
        if (engine_.last_prefill_compressed_from() >= 0 &&
            static_cast<int>(lcp) > engine_.last_prefill_compressed_from() &&
            static_cast<int>(prompt_ids.size()) < 4096) {
            lcp = static_cast<size_t>(engine_.last_prefill_compressed_from());
        }
        out_swa_clamped = false;
        if (engine_.swa_ckpt_raw_pos() > 0 &&
            static_cast<int>(lcp) > engine_.swa_ckpt_raw_pos() &&
            (static_cast<int>(hist.size()) - static_cast<int>(lcp)) > engine_.swa_slack()) {
            lcp = static_cast<size_t>(engine_.swa_ckpt_raw_pos());
            out_swa_clamped = true;
        }
        if (engine_.use_kvarn_global() && lcp > 0) {
            // Align the compressed KV position (not raw token position) to a 128-token KVarN page
            // boundary when rewinding across pages, so PHOTON-compressed turns still hit the cache.
            const int compressed_delta = static_cast<int>(hist.size()) - engine_.cur_pos();
            const int target_pos = static_cast<int>(lcp) - compressed_delta;
            if (target_pos <= 0) {
                lcp = 0;
            } else if ((target_pos & 127) != 0 && (engine_.cur_pos() >> 7) != (target_pos >> 7)) {
                const int aligned_pos = target_pos & ~127;
                lcp = (aligned_pos > 0) ? static_cast<size_t>(aligned_pos + compressed_delta) : 0;
            }
        }
        return lcp;
    };

    auto stash_current_to_host = [&](uint64_t protect_snap_id = 0) {
        if (engine_.host_prefix_budget_bytes() == 0 || engine_.cur_pos() < 512) return;
        std::vector<uint8_t> df2_kv, df2_ckpt_kv;
        int df2_pos = 0, df2_ckpt_pos = 0;
        if (use_df2) {
            (void)dflash_->export_kv_snapshot(df2_kv, df2_pos, df2_ckpt_kv, df2_ckpt_pos);
        }
        (void)engine_.stash_active_prefix(
            df2_kv.empty() ? nullptr : &df2_kv, df2_pos,
            df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv, df2_ckpt_pos,
            protect_snap_id);
    };

    size_t raw_lcp = 0;
    bool swa_clamped = false;
    bool photon_cleared = false;
    size_t lcp = compute_lcp_for_engine(raw_lcp, swa_clamped, photon_cleared);

    bool reuse_failed = false;
    bool host_restored = false;
    const bool no_cache = no_cache_req_.load(std::memory_order_relaxed);
    if (no_cache) {
        // Stash any long live conversation before resetting so one-shot no-cache probes don't evict it.
        stash_current_to_host();
        engine_.reset();
        res.prefix_hit = 0;
        res.prefix_miss_reason = "no_cache_opt_out";
    } else {
        const size_t min_host_lcp = (engine_.photon_enabled() &&
                                     static_cast<int>(prompt_ids.size()) >= engine_.photon_min_tokens())
                                        ? 512 : 256;
        uint64_t host_snap_id = 0;
        size_t host_snap_lcp = 0;
        const bool has_host_match = engine_.find_best_host_prefix(prompt_ids, min_host_lcp, host_snap_id, host_snap_lcp);
        const bool prefer_host = has_host_match && (lcp == 0 || host_snap_lcp > raw_lcp + 512);

        if (!prefer_host && lcp > 0) {
            if (engine_.can_reuse_prefix(static_cast<int>(lcp))) {
                // If a branched/sub-agent prompt shares an early system prompt and would rewind a long
                // live conversation by >= 8K tokens, snapshot the live state before truncating KV.
                if (engine_.cur_pos() >= 16384 &&
                    (engine_.cur_pos() - static_cast<int>(lcp)) >= 8192) {
                    stash_current_to_host(has_host_match ? host_snap_id : 0);
                }
                if (engine_.try_reuse_prefix(static_cast<int>(lcp))) {
                    res.prefix_hit = lcp;
                } else {
                    reuse_failed = true;
                }
            } else {
                reuse_failed = true;
            }
        }
        if (res.prefix_hit == 0) {
            // Note: when can_reuse_prefix() returned false, try_reuse_prefix() was NOT called,
            // so the live GPU KV state is still intact and can be stashed cleanly before reset().
            stash_current_to_host(has_host_match ? host_snap_id : 0);
            if (has_host_match) {
                std::vector<uint8_t> df2_kv, df2_ckpt_kv;
                int df2_pos = 0, df2_ckpt_pos = 0;
                if (engine_.restore_host_prefix(host_snap_id,
                                                use_df2 ? &df2_kv : nullptr, use_df2 ? &df2_pos : nullptr,
                                                use_df2 ? &df2_ckpt_kv : nullptr, use_df2 ? &df2_ckpt_pos : nullptr)) {
                    if (use_df2 && !df2_kv.empty() && df2_pos > 0) {
                        (void)dflash_->import_kv_snapshot(
                            df2_kv, df2_pos,
                            df2_ckpt_kv.empty() ? nullptr : &df2_ckpt_kv, df2_ckpt_pos);
                    }
                    size_t h_raw_lcp = 0;
                    bool h_swa_clamped = false;
                    bool h_photon_cleared = false;
                    const size_t h_lcp = compute_lcp_for_engine(h_raw_lcp, h_swa_clamped, h_photon_cleared);
                    if (h_lcp > 0 && engine_.try_reuse_prefix(static_cast<int>(h_lcp))) {
                        res.prefix_hit = h_lcp;
                        raw_lcp = h_raw_lcp;
                        swa_clamped = h_swa_clamped;
                        photon_cleared = h_photon_cleared;
                        reuse_failed = false;
                        host_restored = true;
                    } else {
                        engine_.reset();
                        res.prefix_hit = 0;
                    }
                } else {
                    engine_.reset();
                    res.prefix_hit = 0;
                }
            } else {
                engine_.reset();
                res.prefix_hit = 0;
            }
        }
    }
    if (res.prefix_hit > 0 && engine_.slot_has_compressed_spans(0)) {
        std::vector<std::pair<int, int>> esc_spans;
        std::vector<std::string> esc_syms;
        if (check_slot_bloom_spill_escalation(
                engine_, tok_, 0, prompt_ids, res.prefix_hit,
                total_bloom_probes_, total_bloom_hits_,
                total_bloom_fp_filtered_, total_bloom_escalations_,
                esc_spans, esc_syms)) {
            res.spill_status = "escalated";
            if (engine_.fixed_frame_enabled()) {
                maybe_rehydrate_fixed_frame_slot(engine_, tok_, 0, prompt_ids, &esc_syms);
            } else {
                engine_.reset();
                if (use_df2) dflash_->reset();
                if (use_eagle3) eagle3_->reset();
                engine_.add_slot_pinned_exact_ranges(0, esc_spans);
                res.prefix_hit = 0;
            }
        }
    }
    if (!no_cache) {
        res.prefix_miss_reason = hf::classify_prefix_miss_reason(
            prev_hist_size, raw_lcp, res.prefix_hit, swa_clamped, photon_cleared, reuse_failed,
            session_switched_.load(std::memory_order_relaxed), host_restored);
    }
    if (const char* pd = std::getenv("NEFON_PREFIX_DIFF_LOG"); pd && pd[0] != '\0' && std::atoi(pd) != 0) {
        const auto& cur_hist = engine_.history_ids();
        std::string ctx_h, ctx_p;
        if (raw_lcp < cur_hist.size() && raw_lcp < prompt_ids.size()) {
            const size_t s = (raw_lcp > 8) ? (raw_lcp - 8) : 0;
            const size_t eh = std::min(cur_hist.size(), raw_lcp + 8);
            const size_t ep = std::min(prompt_ids.size(), raw_lcp + 8);
            for (size_t i = s; i < eh; ++i) ctx_h += tok_.decode_one(cur_hist[i], false);
            for (size_t i = s; i < ep; ++i) ctx_p += tok_.decode_one(prompt_ids[i], false);
        }
        std::fprintf(stderr,
            "[PrefixDiff] rid=%llu hist=%zu prompt=%zu raw_lcp=%zu hit=%zu cur_pos=%d host_restored=%d\n"
            "  hist@diff:   %s\n"
            "  prompt@diff: %s\n",
            static_cast<unsigned long long>(rid), cur_hist.size(), prompt_ids.size(),
            raw_lcp, res.prefix_hit, engine_.cur_pos(), int(host_restored),
            ctx_h.c_str(), ctx_p.c_str());
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            last_prefix_diff_snippet_ = "pos=" + std::to_string(raw_lcp) +
                " hist=[" + ctx_h.substr(0, 64) + "] prompt=[" + ctx_p.substr(0, 64) + "]";
        }
    }

    const int vocab_size = engine_.config().vocab_size;
    std::vector<float> logits(static_cast<size_t>(vocab_size));
    const bool greedy = (params.temperature <= 0.0f && !params.return_logprobs &&
                         params.repeat_penalty == 1.0f && params.presence_penalty == 0.0f &&
                         params.frequency_penalty == 0.0f);

    const auto t_start_gen = std::chrono::steady_clock::now();
    active_req_id_.store(rid);
    active_prompt_tokens_.store(prompt_ids.size());
    active_prefix_hit_.store(res.prefix_hit);
    active_output_tokens_.store(0);
    active_start_ = t_start_gen;
    active_phase_.store(1);
    active_busy_.store(true);
    {
        std::lock_guard<std::mutex> slk(stats_mtx_);
        active_snap_.busy = true;
        active_snap_.phase = 1;
        active_snap_.req_id = rid;
        active_snap_.prompt_tokens = prompt_ids.size();
        active_snap_.prefix_hit = res.prefix_hit;
        active_snap_.output_tokens = 0;
        active_snap_.start = t_start_gen;
        active_snap_.session_id = session_id;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int rem_len = static_cast<int>(prompt_ids.size() - res.prefix_hit);
    auto check_prefill_abort = [&]() -> bool {
        if (should_abort && should_abort()) {
            res.aborted = true;
            res.finish_reason = "abort";
            active_busy_.store(false);
            active_phase_.store(0);
            {
                std::lock_guard<std::mutex> slk(stats_mtx_);
                active_snap_.busy = false;
                active_snap_.phase = 0;
                active_snap_.output_tokens = 0;
            }
            last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
            return true;
        }
        return false;
    };
    int32_t next_tok = 0;
    struct VisualSpanGuard {
        MuseGlimmerEngine& eng;
        bool active = false;
        VisualSpanGuard(MuseGlimmerEngine& e, const std::vector<VisualEmbedSpan>& spans) : eng(e) {
            if (!spans.empty()) {
                eng.set_slot_visual_spans(0, spans);
                active = true;
            }
        }
        ~VisualSpanGuard() {
            if (active) eng.clear_slot_visual_spans(0);
        }
    } visual_guard(engine_, visual_spans);
    int e3_pending_pos = -1;
    if (use_spec) {
        const int df2_init_pos = engine_.fixed_frame_enabled()
            ? static_cast<int>(engine_.slot_logical_pos(0))
            : engine_.cur_pos();
        if (use_df2) {
            if (res.prefix_hit == 0 || !dflash_->restore_checkpoint(df2_init_pos)) {
                dflash_->reset();
            }
        } else if (use_eagle3) {
            if (res.prefix_hit == 0 || !eagle3_->restore_checkpoint_slot(0, df2_init_pos)) {
                eagle3_->reset_slot(0);
            }
        }
        const int tap_window = use_eagle3
            ? std::min(rem_len, eagle3_->swa_window())
            : std::min(rem_len, (rem_len >= 4096) ? 1024 : 512);
        const int head_no_tap = rem_len - tap_window;
        if (head_no_tap > 0) {
            if (check_prefill_abort()) return res;
            if (res.prefix_hit == 0 && hf::atomic_tool_schema_enabled() && prompt_ids.size() >= 4096) {
                engine_.add_slot_pinned_exact_ranges(
                    0,
                    hf::build_atomic_tool_pin_ranges_from_tokens(
                        prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                        [&](int64_t id) { return tok_.decode_one(id, false); },
                        /*front_exact_tokens=*/512));
            }
            engine_.set_prefill_progress_cb([&](int64_t done_raw) {
                active_seq_len_.store(static_cast<int>(done_raw), std::memory_order_relaxed);
                active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
            });
            engine_.prefill_slot(0, prompt_ids.data() + res.prefix_hit, head_no_tap, nullptr,
                                 prompt_ids.data() + res.prefix_hit + head_no_tap, tap_window);
            engine_.set_prefill_progress_cb({});
            index_slot_bloom_spill(engine_, tok_, 0, prompt_ids);
            if (engine_.fixed_frame_enabled() && res.prefix_hit == 0) {
                maybe_rehydrate_fixed_frame_slot(engine_, tok_, 0, prompt_ids);
            }
        }
        if (check_prefill_abort()) return res;
        float* taps_buf = use_eagle3 ? eagle3_->taps_buffer() : dflash_->taps_buffer();
        int e3_chunk_off = 0;
        const size_t tail_base = res.prefix_hit + size_t(head_no_tap);
        next_tok = engine_.prefill_with_taps(
            prompt_ids.data() + tail_base,
            tap_window,
            taps_buf,
            [&](int past_len, int chunk_len, const float* d_taps) {
                if (use_df2) {
                    dflash_->accept_context(past_len, chunk_len, d_taps);
                } else if (use_eagle3) {
                    const size_t p_start = tail_base + size_t(e3_chunk_off);
                    const bool is_final = (e3_chunk_off + chunk_len >= tap_window);
                    const int n_known = is_final ? (chunk_len - 1) : chunk_len;
                    if (n_known > 0 && p_start + size_t(n_known) < prompt_ids.size()) {
                        eagle3_->accept_context_slot(
                            0, past_len, n_known, d_taps, chunk_len, 0,
                            prompt_ids.data() + p_start + 1, /*compute_last_logits=*/false);
                    }
                    if (is_final && chunk_len > 0) {
                        eagle3_->stash_pending_tap_slot(0, d_taps, chunk_len, chunk_len - 1);
                        e3_pending_pos = past_len + chunk_len - 1;
                    }
                    e3_chunk_off += chunk_len;
                }
            },
            greedy ? nullptr : logits.data());
    } else {
        if (check_prefill_abort()) return res;
        if (engine_.fixed_frame_enabled() &&
            res.prefix_hit == 0 &&
            prompt_ids.size() > static_cast<size_t>(engine_.fixed_frame_config().frame_cap()) &&
            rem_len > 256) {
            const int tail_q = std::min(256, rem_len / 4);
            const int head_len = rem_len - tail_q;
            (void)engine_.prefill(prompt_ids.data() + res.prefix_hit, head_len, nullptr);
            if (check_prefill_abort()) return res;
            maybe_rehydrate_fixed_frame_slot(engine_, tok_, 0, prompt_ids);
            next_tok = engine_.prefill(
                prompt_ids.data() + res.prefix_hit + head_len,
                tail_q,
                greedy ? nullptr : logits.data());
        } else {
            next_tok = engine_.prefill(
                prompt_ids.data() + res.prefix_hit,
                rem_len,
                greedy ? nullptr : logits.data());
            index_slot_bloom_spill(engine_, tok_, 0, prompt_ids);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (use_df2) {
        const int df2_ckpt_pos = engine_.fixed_frame_enabled()
            ? static_cast<int>(engine_.slot_logical_pos(0))
            : engine_.cur_pos();
        dflash_->save_checkpoint(df2_ckpt_pos);
    }
    engine_.save_prefill_checkpoint();
    active_seq_len_.store(engine_.fixed_frame_enabled()
                              ? static_cast<int>(engine_.slot_logical_pos(0))
                              : engine_.cur_pos(),
                          std::memory_order_relaxed);
    active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
    active_start_ = t1;
    active_phase_.store(2);
    {
        std::lock_guard<std::mutex> slk(stats_mtx_);
        active_snap_.phase = 2;
        active_snap_.start = t1;
    }

    TokenLogprobEntry pending_lp;
    bool has_pending_lp = false;
    if (!greedy) {
        next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                 params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                 &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
        has_pending_lp = params.return_logprobs;
    }
    if (use_eagle3 && e3_pending_pos >= 0) {
        eagle3_->commit_pending_tap_slot(0, e3_pending_pos, next_tok);
        const int e3_ckpt_pos = engine_.fixed_frame_enabled()
            ? static_cast<int>(engine_.slot_logical_pos(0))
            : engine_.cur_pos();
        eagle3_->save_checkpoint_slot(0, e3_ckpt_pos);
    }

    std::string generated_text;
    const int max_avail = std::max(0, engine_.max_seq_len() - engine_.cur_pos() - 1);
    const int limit = std::min(params.max_tokens, max_avail);
    bool started_in_user_channel = false;
    if (!prompt_ids.empty()) {
        const size_t tail_n = std::min<size_t>(prompt_ids.size(), 8);
        std::string tail;
        for (size_t ti = prompt_ids.size() - tail_n; ti < prompt_ids.size(); ++ti) {
            tail += tok_.decode_one(prompt_ids[ti], false);
        }
        if (tail.find("to=user<|message|>") != std::string::npos) {
            started_in_user_channel = true;
        }
    }
    bool think_budget_hit = started_in_user_channel;
    bool think_switch_done = started_in_user_channel;

    auto emit_tok = [&](int64_t tok) -> int {
        if (has_pending_lp) {
            res.token_logprobs.push_back(std::move(pending_lp));
            has_pending_lp = false;
        }
        const bool in_reasoning =
            (generated_text.find("to=user<|message|>") == std::string::npos &&
             generated_text.find("<atem:function_calls>") == std::string::npos &&
             generated_text.find("<|call|>") == std::string::npos);
        // Returns: 0 = continue, 1 = stop/hit_stop, 2 = abort, 3 = length, 4 = think_budget_hit
        if (tok_.is_stop_token(tok)) {
            if (!think_budget_hit && in_reasoning &&
                static_cast<int>(res.gen_ids.size()) + 64 < limit) {
                think_budget_hit = true;
                return 4;
            }
            res.finish_reason = "stop";
            return 1;
        }
        res.gen_ids.push_back(tok);
        active_output_tokens_.store(res.gen_ids.size());
        active_seq_len_.store(engine_.fixed_frame_enabled()
                                  ? static_cast<int>(engine_.slot_logical_pos(0))
                                  : engine_.cur_pos(),
                              std::memory_order_relaxed);
        active_kv_used_tokens_.store(engine_.used_kv_tokens(), std::memory_order_relaxed);
        generated_text += tok_.decode_one(tok, false);
        for (const auto& s : params.stop_sequences) {
            if (!s.empty() && generated_text.size() >= s.size() &&
                generated_text.compare(generated_text.size() - s.size(), s.size(), s) == 0) {
                res.finish_reason = "stop";
                res.matched_stop_sequence = s;
                return 1;
            }
        }
        if (on_token && !on_token(tok)) {
            res.aborted = true;
            res.finish_reason = "abort";
            return 2;
        }
        if (static_cast<int>(res.gen_ids.size()) >= limit) {
            res.finish_reason = "length";
            return 3;
        }
        if (params.think_budget > 0 && !think_budget_hit &&
            static_cast<int>(res.gen_ids.size()) >= params.think_budget &&
            generated_text.find("to=user<|message|>") == std::string::npos &&
            generated_text.find("<atem:function_calls>") == std::string::npos &&
            generated_text.find("<|call|>") == std::string::npos) {
            think_budget_hit = true;
            return 4;
        }
        // Degenerate periodic token-loop breaker (periods 1..16)
        if (hf::has_token_repeat_loop(res.gen_ids)) {
            const bool in_r = (!think_budget_hit &&
                generated_text.find("to=user<|message|>") == std::string::npos &&
                generated_text.find("<atem:function_calls>") == std::string::npos &&
                generated_text.find("<|call|>") == std::string::npos);
            std::fprintf(stderr,
                "[MuseGlimmerHttpServer] repeat-loop breaker triggered (rid=%llu gen=%zu in_reasoning=%d)\n",
                static_cast<unsigned long long>(rid), res.gen_ids.size(), in_r ? 1 : 0);
            if (in_r) {
                think_budget_hit = true;
                return 4;
            }
            res.finish_reason = "stop";
            return 1;
        }
        return 0;
    };

    const auto t2 = std::chrono::steady_clock::now();
    const bool use_topk64 = (!greedy && !params.return_logprobs &&
                             params.repeat_penalty == 1.0f && params.presence_penalty == 0.0f &&
                             params.frequency_penalty == 0.0f &&
                             params.top_k <= 64);
    bool df2_fallback_m1 = false;
    if (use_spec && limit > 1) {
        const int B = use_eagle3 ? 16 : dflash_->block_size();
        float* spec_taps_buf = use_eagle3 ? eagle3_->taps_buffer() : dflash_->taps_buffer();
        const char* env_verify_b = std::getenv("NEFON_MUSE_VERIFY_B");
        const bool has_explicit_verify_b = (env_verify_b && env_verify_b[0] != '\0');
        const bool adaptive_verify_b = (!has_explicit_verify_b &&
                                        std::getenv("NEFON_NO_ADAPTIVE_VERIFY_B") == nullptr &&
                                        (std::getenv("NEFON_ADAPTIVE_VERIFY_B") != nullptr ||
                                         []() {
                                             static const bool v = []() {
                                                 int dev = 0;
                                                 cudaDeviceProp prop{};
                                                 if (cudaGetDevice(&dev) == cudaSuccess &&
                                                     cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                                                     return (prop.integrated != 0 &&
                                                             prop.multiProcessorCount > 0 &&
                                                             prop.multiProcessorCount <= 16);
                                                 }
                                                 return false;
                                             }();
                                             return v;
                                         }()));
        const int max_tree_B = [&]() {
            if (has_explicit_verify_b) {
                const int v = std::atoi(env_verify_b);
                if (v <= 8) return std::min(B, 8);
                if (v <= 16) return B;
                if (v >= 32) return (B == 16 && engine_.supports_verify_b32()) ? 32 : B;
            }
            return B;
        }();
        const int max_ngram_B = [&]() {
            if (has_explicit_verify_b && std::atoi(env_verify_b) <= 16) {
                return std::min(B, std::max(8, std::atoi(env_verify_b)));
            }
            return (B == 16 && engine_.supports_verify_b32()) ? 32 : B;
        }();
        const int max_verify_B = std::max(max_tree_B, max_ngram_B);
        const int buf_B = std::max(B, max_verify_B);
        const float df2_expand_floor = []() {
            if (const char* ef = std::getenv("NEFON_DF2_EXPAND_FLOOR"); ef && ef[0] != '\0') {
                return std::max(0.0f, static_cast<float>(std::atof(ef)));
            }
            return 0.08f;
        }();
        const bool use_echo_fastpath = (std::getenv("NEFON_NO_ECHO_FASTPATH") == nullptr);
        const float df2_expand_floor_8 = []() {
            if (const char* ef = std::getenv("NEFON_DF2_EXPAND_FLOOR_8"); ef && ef[0] != '\0') {
                return std::max(0.0f, static_cast<float>(std::atof(ef)));
            }
            return 0.0f;
        }();
        std::vector<int64_t> draft_block(static_cast<size_t>(buf_B));
        std::vector<int32_t> argmax_all(static_cast<size_t>(buf_B));
        std::vector<int32_t> topk_ids(use_topk64 ? size_t(buf_B) * 64ULL : 0);
        std::vector<float> topk_vals(use_topk64 ? size_t(buf_B) * 64ULL : 0);
        std::vector<float> logits_all((!greedy && !use_topk64) ? size_t(buf_B) * size_t(vocab_size) : 0);
        const bool df2_dbg = (std::getenv("NEFON_DF2_DEBUG") != nullptr);
        const bool use_ngram = (std::getenv("NEFON_NO_DF2_NGRAM") == nullptr);
        const bool use_df2_tree = (std::getenv("NEFON_NO_DF2_TREE") == nullptr);
        const bool use_dyn_tree = use_eagle3 || ((std::getenv("NEFON_DF2_NO_DYN_TREE") == nullptr) && dflash_->has_selector());
        NgramDraftMatcher& ngram = solo_ngram_;
        if (use_ngram) {
            ngram.follow(prompt_ids.data(), prompt_ids.size());
        }
        MuseDraftPlanner& planner = solo_planner_;
        if (use_dyn_tree || draft_corpus_ || use_echo_fastpath) {
            planner.reset_step_state();
            planner.echo.follow(prompt_ids.data(), prompt_ids.size());
        }
        if (use_df2 && dflash_ && dflash_->is_initialized()) {
            dflash_->update_session_hot_tokens(prompt_ids.data(), prompt_ids.size());
        }
        double dbg_draft_ms = 0.0, dbg_verify_ms = 0.0, dbg_accept_ms = 0.0;
        int mtp_hidden_row = -1;
        const bool df2_adaptive_enabled = []() {
            const char* s = std::getenv("NEFON_DF2_ADAPTIVE");
            if (s && s[0] != '\0') return std::atoi(s) != 0;
            return true;
        }();
        const double df2_adaptive_min_acc = []() {
            const char* s = std::getenv("NEFON_DF2_ADAPTIVE_MIN_ACC");
            if (s && s[0] != '\0') return std::max(0.0, std::atof(s));
            return 0.45;
        }();
        double df2_ema_acc = 1.5;
        int df2_low_ema_streak = 0;
        bool adaptive_b16 = true;

        while (static_cast<int>(res.gen_ids.size()) < limit) {
            if (tok_.is_stop_token(next_tok)) {
                res.finish_reason = "stop";
                break;
            }
            if (engine_.fixed_frame_enabled() &&
                engine_.cur_pos() + max_verify_B > engine_.fixed_frame_config().frame_cap()) {
                engine_.compact_fixed_frame_slot(0, max_verify_B);
            }
            const int base_pos = engine_.cur_pos();
            const int df2_base_pos = engine_.fixed_frame_enabled()
                ? static_cast<int>(engine_.slot_logical_pos(0))
                : base_pos;
            if (df2_base_pos + B > engine_.max_seq_len()) {
                res.finish_reason = "length";
                break;
            }
            const auto td0 = std::chrono::steady_clock::now();
            const bool want_ngram_b32 = (max_ngram_B >= 32) &&
                                        (df2_base_pos + 32 <= engine_.max_seq_len()) &&
                                        engine_.can_allocate_tokens(32) &&
                                        (!engine_.fixed_frame_enabled() ||
                                         base_pos + 32 <= engine_.fixed_frame_config().frame_cap()) &&
                                        (!engine_.use_kvarn_global() || ((base_pos & 127) + 32 < 128));
            const bool kvarn_fits_16 = (!engine_.use_kvarn_global() || ((base_pos & 127) + 16 < 128));
            const bool kvarn_fits_8  = (!engine_.use_kvarn_global() || ((base_pos & 127) + 8 < 128));
            const bool want_tree_b32 = (max_tree_B >= 32) && want_ngram_b32;
            const bool eff_cap_8 = adaptive_verify_b && !adaptive_b16;
            const int eff_max_tree_B = eff_cap_8 ? std::min(max_tree_B, 8) : max_tree_B;
            const int tree_cap = (want_tree_b32 && !eff_cap_8) ? 32 : ((eff_max_tree_B >= 16 && kvarn_fits_16) ? 16 : 8);
            const int ngram_B = std::min(B, max_ngram_B);
            const int ngram_min_avail = std::min(8, ngram_B);
            int verify_B = std::min(B, eff_max_tree_B);
            bool ngram_hit = false;
            bool echo_fp_hit = false;
            if (use_ngram) {
                const int b32_req_len = ngram.has_streak() ? 8 : 12;
                if (want_ngram_b32 && ngram.try_match_fastpath(next_tok, 32, draft_block.data(), /*min_avail=*/16, b32_req_len)) {
                    ngram_hit = true;
                    verify_B = 32;
                } else if (ngram.try_match_fastpath(next_tok, ngram_B, draft_block.data(), ngram_min_avail, 4)) {
                    ngram_hit = true;
                    verify_B = ngram_B;
                }
            }
            if (!ngram_hit && use_echo_fastpath) {
                const int e_b32_req = planner.echo.has_fastpath_streak() ? 10 : 14;
                if (want_ngram_b32 && planner.echo.try_history_fastpath(next_tok, 32, draft_block.data(), /*min_avail=*/16, e_b32_req)) {
                    ngram_hit = true;
                    echo_fp_hit = true;
                    verify_B = 32;
                } else if (planner.echo.try_history_fastpath(next_tok, ngram_B, draft_block.data(), ngram_min_avail, /*min_match=*/6)) {
                    ngram_hit = true;
                    echo_fp_hit = true;
                    verify_B = ngram_B;
                }
            }
            if (!ngram_hit && draft_corpus_) {
                if (want_ngram_b32 && planner.echo.try_corpus_fastpath(next_tok, 32, draft_block.data(), /*min_avail=*/16, /*min_match=*/12)) {
                    ngram_hit = true;
                    verify_B = 32;
                } else if (planner.echo.try_corpus_fastpath(next_tok, ngram_B, draft_block.data(), ngram_min_avail, /*min_match=*/6)) {
                    ngram_hit = true;
                    verify_B = ngram_B;
                }
            }
            const bool can_tree = (B == 16) && !ngram_hit && use_df2_tree && (base_pos >= 64) &&
                                  (use_dyn_tree ? kvarn_fits_8 : kvarn_fits_16);
            bool used_dyn_tree = false;
            MuseDraftTree dyn_tree;
            if (!ngram_hit) {
                if (use_eagle3) {
                    if (can_tree && eagle3_->draft_tree_slot(
                            0, next_tok, df2_base_pos, dyn_tree, tree_cap,
                            greedy ? 0.0 : static_cast<double>(params.temperature),
                            &rng_state, &planner.echo)) {
                        const int nn = static_cast<int>(dyn_tree.nodes.size());
                        verify_B = (nn <= 8) ? 8 : ((nn <= 16) ? 16 : 32);
                        while (static_cast<int>(dyn_tree.nodes.size()) < verify_B) {
                            MuseDraftTreeNode pad;
                            pad.token = static_cast<int32_t>(next_tok);
                            pad.parent = 0;
                            pad.depth = 1;
                            dyn_tree.nodes.push_back(std::move(pad));
                        }
                        uint32_t tree_masks[32] = {};
                        int32_t tree_depths[32] = {};
                        dyn_tree.fill_gpu_tables(tree_masks, tree_depths);
                        for (int i = 0; i < verify_B; ++i) {
                            draft_block[static_cast<size_t>(i)] = static_cast<int64_t>(dyn_tree.nodes[static_cast<size_t>(i)].token);
                        }
                        engine_.set_dynamic_tree(tree_masks, tree_depths, verify_B);
                        used_dyn_tree = true;
                    } else if (eagle3_->draft_tree_slot(
                            0, next_tok, df2_base_pos, dyn_tree, 8,
                            greedy ? 0.0 : static_cast<double>(params.temperature),
                            &rng_state, &planner.echo)) {
                        // Linear greedy chain fallback when `!can_tree` (base_pos < 64 or KVarN 128-tok boundary)
                        int cur = 0;
                        int len = 0;
                        draft_block[len++] = next_tok;
                        while (len < 6) {
                            int best_c = -1;
                            float best_r = -1.0f;
                            for (int i = cur + 1; i < static_cast<int>(dyn_tree.nodes.size()); ++i) {
                                if (dyn_tree.nodes[size_t(i)].parent == cur && dyn_tree.nodes[size_t(i)].reach > best_r) {
                                    best_r = dyn_tree.nodes[size_t(i)].reach;
                                    best_c = i;
                                }
                            }
                            if (best_c < 0) break;
                            draft_block[len++] = static_cast<int64_t>(dyn_tree.nodes[size_t(best_c)].token);
                            cur = best_c;
                        }
                        verify_B = std::max(2, len);
                        if (len < 2) draft_block[1] = next_tok;
                    } else {
                        verify_B = 2;
                        draft_block[0] = next_tok;
                        draft_block[1] = next_tok;
                    }
                } else if (can_tree && use_dyn_tree) {
                    int32_t sel_ids[15 * 16];
                    float sel_lattice[15 * 256];
                    if (dflash_->draft_lattice_slot(0, next_tok, df2_base_pos, sel_ids, sel_lattice, draft_block.data())) {
                        int32_t dr_c0 = 0, dr_c1 = 0, dr_c2 = 0;
                        float dr_p0 = 1.0f, dr_p1 = 0.0f;
                        int64_t dr_b0[6] = {}, dr_b1[6] = {};
                        const bool use_dr = (tree_cap >= 16) && kvarn_fits_16 &&
                            planner.check_dual_root_fork(
                                sel_ids, sel_lattice, engine_.config().logit_scale,
                                greedy ? 0.0 : static_cast<double>(params.temperature),
                                dr_c0, dr_c1, dr_c2, dr_p0, dr_p1) &&
                            dflash_->draft_dual_root_slot(0, next_tok, dr_c0, dr_c1, df2_base_pos, dr_b0, dr_b1);
                        if (use_dr) {
                            dyn_tree = planner.build_dual_root_tree(next_tok, dr_c0, dr_c1, dr_c2, dr_b0, dr_b1);
                        } else {
                            dyn_tree = planner.build(
                                next_tok, sel_ids, sel_lattice,
                                engine_.config().logit_scale,
                                greedy ? 0.0 : static_cast<double>(params.temperature),
                                tree_cap, rng_state,
                                df2_expand_floor, df2_expand_floor_8);
                        }
                        const int nn = static_cast<int>(dyn_tree.nodes.size());
                        verify_B = (nn <= 8) ? 8 : ((nn <= 16) ? 16 : 32);
                        while (static_cast<int>(dyn_tree.nodes.size()) < verify_B) {
                            MuseDraftTreeNode pad;
                            pad.token = static_cast<int32_t>(next_tok);
                            pad.parent = 0;
                            pad.depth = 1;
                            dyn_tree.nodes.push_back(std::move(pad));
                        }
                        uint32_t tree_masks[32] = {};
                        int32_t tree_depths[32] = {};
                        dyn_tree.fill_gpu_tables(tree_masks, tree_depths);
                        for (int i = 0; i < verify_B; ++i) {
                            draft_block[static_cast<size_t>(i)] = static_cast<int64_t>(dyn_tree.nodes[static_cast<size_t>(i)].token);
                        }
                        engine_.set_dynamic_tree(tree_masks, tree_depths, verify_B);
                        used_dyn_tree = true;
                    }
                }
                if (!used_dyn_tree && use_df2) {
                    int64_t mtp1_tok = -1;
                    if (mtp1_ && mtp1_->is_initialized() && mtp_hidden_row >= 0) {
                        const float* h_ptr = engine_.hidden_buffer() +
                            size_t(mtp_hidden_row) * size_t(engine_.config().hidden_size);
                        mtp1_tok = mtp1_->predict_next(next_tok, h_ptr);
                    }
                    int64_t top2_04[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                    dflash_->draft_block(next_tok, df2_base_pos, draft_block.data(), mtp1_tok,
                                         can_tree ? top2_04 : nullptr);
                    if (use_ngram) {
                        (void)ngram.try_splice_tail(next_tok, B, draft_block.data(), /*min_avail=*/4);
                    }
                    if (can_tree) {
                        draft_block[11] = (top2_04[1] >= 0) ? top2_04[1] : draft_block[1];
                        draft_block[12] = (top2_04[9] >= 0) ? top2_04[9] : draft_block[5];
                        draft_block[13] = (top2_04[5] >= 0) ? top2_04[5] : draft_block[3];
                        draft_block[14] = (top2_04[3] >= 0) ? top2_04[3] : draft_block[2];
                        draft_block[15] = (top2_04[7] >= 0) ? top2_04[7] : draft_block[4];
                    }
                }
            }
            const auto td1 = std::chrono::steady_clock::now();
            if (!used_dyn_tree) {
                engine_.set_tree_mode(can_tree && use_df2);
            }
            if (use_topk64) {
                engine_.verify_block_topk64(draft_block.data(), verify_B, argmax_all.data(),
                                            topk_ids.data(), topk_vals.data(), spec_taps_buf);
            } else {
                engine_.verify_block(draft_block.data(), verify_B, argmax_all.data(),
                                     greedy ? nullptr : logits_all.data(), spec_taps_buf);
            }
            engine_.set_tree_mode(false);
            const auto td2 = std::chrono::steady_clock::now();
            const double step_draft_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            const double step_verify_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();
            if (df2_dbg) {
                dbg_draft_ms += step_draft_ms;
                dbg_verify_ms += step_verify_ms;
            }
            ++res.spec_steps;
            if (df2_dbg && res.spec_steps <= 8) {
                std::fprintf(stderr, "[DF2 step=%llu B=%d tree=%d pos=%d draft=%.1fms verify=%.1fms] draft:",
                             (unsigned long long)res.spec_steps, verify_B, used_dyn_tree ? 2 : (can_tree ? 1 : 0),
                             base_pos, step_draft_ms, step_verify_ms);
                for (int j = 0; j < 6; ++j) std::fprintf(stderr, " %lld", (long long)draft_block[j]);
                std::fprintf(stderr, " | target:");
                for (int j = 0; j < 5; ++j) std::fprintf(stderr, " %d", argmax_all[j]);
                std::fprintf(stderr, "\n");
            }

            auto sample_row = [&](int slot, TokenLogprobEntry* lp_out = nullptr) -> int32_t {
                if (greedy) return argmax_all[size_t(slot)];
                if (use_topk64) {
                    return sample_topk_candidates(topk_ids.data() + size_t(slot) * 64ULL,
                                                  topk_vals.data() + size_t(slot) * 64ULL,
                                                  64, params.temperature, params.top_p, params.top_k, rng_state);
                }
                return sample_logits(logits_all.data() + size_t(slot) * size_t(vocab_size),
                                     vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                     params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                     &res.gen_ids, params.return_logprobs ? lp_out : nullptr, params.top_logprobs);
            };

            int k_acc = 1;
            int accepted_slots[32] = {0};
            int64_t accepted_toks[32] = {draft_block[0]};
            TokenLogprobEntry accepted_lps[32];
            TokenLogprobEntry bonus_lp;
            bool has_bonus_lp = false;
            int64_t bonus_tok = 0;
            bool stopped = false;

            if (used_dyn_tree) {
                int at = 0;
                while (true) {
                    int32_t chosen = 0;
                    TokenLogprobEntry row_lp;
                    if (greedy) {
                        chosen = argmax_all[static_cast<size_t>(at)];
                    } else if (use_topk64) {
                        const auto dist = build_topk_distribution(
                            topk_ids.data() + static_cast<size_t>(at) * 64ULL,
                            topk_vals.data() + static_cast<size_t>(at) * 64ULL,
                            64, params.temperature, params.top_p, params.top_k);
                        chosen = planner.choose_stochastic(dyn_tree, at, dist, rng_state);
                    } else {
                        chosen = sample_row(at, &row_lp);
                    }
                    const int nxt = (k_acc < verify_B) ? dyn_tree.find_child(at, chosen) : -1;
                    if (nxt >= 0) {
                        accepted_slots[k_acc] = nxt;
                        accepted_toks[k_acc] = chosen;
                        if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                        ++k_acc;
                        at = nxt;
                    } else {
                        bonus_tok = chosen;
                        if (params.return_logprobs) { bonus_lp = std::move(row_lp); has_bonus_lp = true; }
                        break;
                    }
                }
                int emitted = 0;
                int stop_status = 0;
                for (int i = 0; i < k_acc; ++i) {
                    if (i > 0) {
                        ++res.spec_accepted;
                        if (params.return_logprobs) {
                            pending_lp = std::move(accepted_lps[i]);
                            has_pending_lp = true;
                        }
                    }
                    if (use_ngram) ngram.push_token(accepted_toks[i]);
                    planner.echo.push_token(accepted_toks[i]);
                    ++emitted;
                    stop_status = emit_tok(accepted_toks[i]);
                    if (stop_status != 0) {
                        stopped = true;
                        break;
                    }
                }
                k_acc = emitted;
                engine_.commit_tree_slots(base_pos, accepted_slots, k_acc, accepted_toks,
                                          spec_taps_buf, verify_B);
                mtp_hidden_row = accepted_slots[k_acc - 1];
                if (stopped && stop_status == 4) {
                    stopped = false;
                }
            } else if (can_tree && use_df2) {
                TokenLogprobEntry row_lp;
                const int32_t t0 = sample_row(0, &row_lp);
                if (t0 == draft_block[1]) {
                    accepted_slots[k_acc] = 1;
                    accepted_toks[k_acc] = t0;
                    if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                    ++k_acc;
                    const int32_t t1 = sample_row(1, &row_lp);
                    if (t1 == draft_block[2]) {
                        accepted_slots[k_acc] = 2;
                        accepted_toks[k_acc] = t1;
                        if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                        ++k_acc;
                        for (int j = 2; j <= 9; ++j) {
                            const int32_t tj = sample_row(j, &row_lp);
                            if (tj == draft_block[size_t(j + 1)]) {
                                accepted_slots[k_acc] = j + 1;
                                accepted_toks[k_acc] = tj;
                                if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                                ++k_acc;
                                if (j == 9) { bonus_tok = sample_row(10, &bonus_lp); has_bonus_lp = params.return_logprobs; }
                            } else if (j == 2 && tj == draft_block[13]) {
                                accepted_slots[k_acc] = 13;
                                accepted_toks[k_acc] = tj;
                                if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                                ++k_acc;
                                bonus_tok = sample_row(13, &bonus_lp);
                                has_bonus_lp = params.return_logprobs;
                                break;
                            } else if (j == 3 && tj == draft_block[15]) {
                                accepted_slots[k_acc] = 15;
                                accepted_toks[k_acc] = tj;
                                if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                                ++k_acc;
                                bonus_tok = sample_row(15, &bonus_lp);
                                has_bonus_lp = params.return_logprobs;
                                break;
                            } else if (j == 4 && tj == draft_block[12]) {
                                accepted_slots[k_acc] = 12;
                                accepted_toks[k_acc] = tj;
                                if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                                ++k_acc;
                                bonus_tok = sample_row(12, &bonus_lp);
                                has_bonus_lp = params.return_logprobs;
                                break;
                            } else {
                                bonus_tok = tj;
                                if (params.return_logprobs) { bonus_lp = std::move(row_lp); has_bonus_lp = true; }
                                break;
                            }
                        }
                    } else if (t1 == draft_block[14]) {
                        accepted_slots[k_acc] = 14;
                        accepted_toks[k_acc] = t1;
                        if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                        ++k_acc;
                        bonus_tok = sample_row(14, &bonus_lp);
                        has_bonus_lp = params.return_logprobs;
                    } else {
                        bonus_tok = t1;
                        if (params.return_logprobs) { bonus_lp = std::move(row_lp); has_bonus_lp = true; }
                    }
                } else if (t0 == draft_block[11]) {
                    accepted_slots[k_acc] = 11;
                    accepted_toks[k_acc] = t0;
                    if (params.return_logprobs) accepted_lps[k_acc] = std::move(row_lp);
                    ++k_acc;
                    bonus_tok = sample_row(11, &bonus_lp);
                    has_bonus_lp = params.return_logprobs;
                } else {
                    bonus_tok = t0;
                    if (params.return_logprobs) { bonus_lp = std::move(row_lp); has_bonus_lp = true; }
                }

                int emitted = 0;
                int stop_status = 0;
                for (int i = 0; i < k_acc; ++i) {
                    if (i > 0) {
                        ++res.spec_accepted;
                        if (params.return_logprobs) {
                            pending_lp = std::move(accepted_lps[i]);
                            has_pending_lp = true;
                        }
                    }
                    if (use_ngram) ngram.push_token(accepted_toks[i]);
                    ++emitted;
                    stop_status = emit_tok(accepted_toks[i]);
                    if (stop_status != 0) {
                        stopped = true;
                        break;
                    }
                }
                k_acc = emitted;
                engine_.commit_tree_slots(base_pos, accepted_slots, k_acc, accepted_toks,
                                          spec_taps_buf, verify_B);
                mtp_hidden_row = accepted_slots[k_acc - 1];
                if (stopped && stop_status == 4) {
                    // Signal outer post-rewind block to inject think->user switch and keep DFlash-2 active.
                    stopped = false;
                }
            } else {
                if (use_ngram) ngram.push_token(draft_block[0]);
                if (use_dyn_tree || use_echo_fastpath) planner.echo.push_token(draft_block[0]);
                int status = emit_tok(draft_block[0]);
                if (status != 0) {
                    if (status != 4) stopped = true;
                } else {
                    for (int j = 0; j < verify_B - 1; ++j) {
                        TokenLogprobEntry row_lp;
                        const int32_t t_tok = sample_row(j, &row_lp);
                        if (t_tok == draft_block[size_t(j + 1)]) {
                            ++k_acc;
                            ++res.spec_accepted;
                            if (use_ngram) ngram.push_token(t_tok);
                            if (use_dyn_tree || use_echo_fastpath) planner.echo.push_token(t_tok);
                            if (params.return_logprobs) {
                                pending_lp = std::move(row_lp);
                                has_pending_lp = true;
                            }
                            status = emit_tok(t_tok);
                            if (status != 0) {
                                if (status != 4) stopped = true;
                                break;
                            }
                        } else {
                            bonus_tok = t_tok;
                            if (params.return_logprobs) { bonus_lp = std::move(row_lp); has_bonus_lp = true; }
                            break;
                        }
                        if (j == verify_B - 2) {
                            bonus_tok = sample_row(verify_B - 1, &bonus_lp);
                            has_bonus_lp = params.return_logprobs;
                        }
                    }
                }
                mtp_hidden_row = k_acc - 1;
            }

            engine_.rewind_to(base_pos + k_acc);
            if (used_dyn_tree) planner.note_step_acceptance(k_acc);
            planner.target_cache.observe_step(
                accepted_toks, k_acc, stopped ? -1 : bonus_tok,
                planner.echo.tail_at(k_acc + 1), planner.echo.tail_at(k_acc));
            if (echo_fp_hit) planner.echo.note_fastpath_result(k_acc);
            else planner.echo.note_non_fastpath();
            if (ngram_hit && !echo_fp_hit) ngram.note_fastpath_result(k_acc);
            else ngram.note_non_fastpath();
            if (stopped) break;
            const auto td3 = std::chrono::steady_clock::now();
            if (use_eagle3) {
                int64_t e3_next[32] = {};
                for (int i = 0; i < k_acc - 1; ++i) {
                    e3_next[i] = used_dyn_tree ? accepted_toks[i + 1] : draft_block[size_t(i + 1)];
                }
                e3_next[k_acc - 1] = bonus_tok;
                eagle3_->accept_context_slot(0, df2_base_pos, k_acc, spec_taps_buf, verify_B, 0, e3_next, true);
            } else {
                dflash_->accept_context(df2_base_pos, k_acc, dflash_->taps_buffer(), verify_B);
            }
            const auto td4 = std::chrono::steady_clock::now();
            if (df2_dbg) {
                dbg_accept_ms += std::chrono::duration<double, std::milli>(td4 - td3).count();
            }
            if (think_budget_hit && !think_switch_done) {
                think_switch_done = true;
                if (res.aborted || static_cast<int>(res.gen_ids.size()) >= limit) break;
                const std::vector<int64_t> switch_ids =
                    tok_.encode("<|eom|><|start|>assistant to=user<|message|>", true);
                if (switch_ids.empty() ||
                    engine_.cur_pos() + static_cast<int>(switch_ids.size()) >= engine_.max_seq_len()) {
                    break;
                }
                for (int64_t st : switch_ids) {
                    res.gen_ids.push_back(st);
                    generated_text += tok_.decode_one(st, false);
                    if (use_ngram) ngram.push_token(st);
                    if (on_token && !on_token(st)) {
                        res.aborted = true;
                        res.finish_reason = "abort";
                        break;
                    }
                }
                if (res.aborted) break;
                int sw_e3_off = 0;
                int sw_e3_pend_pos = -1;
                next_tok = engine_.prefill_with_taps(
                    switch_ids.data(), static_cast<int>(switch_ids.size()),
                    spec_taps_buf,
                    [&](int past_len, int chunk_len, const float* d_taps) {
                        if (use_eagle3) {
                            const bool is_f = (sw_e3_off + chunk_len >= static_cast<int>(switch_ids.size()));
                            const int nk = is_f ? (chunk_len - 1) : chunk_len;
                            if (nk > 0) {
                                eagle3_->accept_context_slot(0, past_len, nk, d_taps, chunk_len, 0,
                                                             switch_ids.data() + sw_e3_off + 1, false);
                            }
                            if (is_f && chunk_len > 0) {
                                eagle3_->stash_pending_tap_slot(0, d_taps, chunk_len, chunk_len - 1);
                                sw_e3_pend_pos = past_len + chunk_len - 1;
                            }
                            sw_e3_off += chunk_len;
                        } else {
                            dflash_->accept_context(past_len, chunk_len, d_taps);
                        }
                    },
                    greedy ? nullptr : logits.data());
                if (!greedy) {
                    next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                             params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                             &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                    has_pending_lp = params.return_logprobs;
                }
                if (use_eagle3 && sw_e3_pend_pos >= 0) {
                    eagle3_->commit_pending_tap_slot(0, sw_e3_pend_pos, next_tok);
                }
                mtp_hidden_row = -1;
                continue;
            }
            next_tok = bonus_tok;
            if (has_bonus_lp) {
                pending_lp = std::move(bonus_lp);
                has_pending_lp = true;
            }
            const int acc_draft = std::max(0, k_acc - 1);
            df2_ema_acc = 0.85 * df2_ema_acc + 0.15 * double(acc_draft);
            if (acc_draft >= 6) adaptive_b16 = true;
            else if (acc_draft <= 4) adaptive_b16 = false;
            if (df2_ema_acc < df2_adaptive_min_acc) {
                ++df2_low_ema_streak;
            } else {
                df2_low_ema_streak = 0;
            }
            if (B >= 8 && res.spec_steps >= 8 &&
                df2_adaptive_enabled &&
                df2_low_ema_streak >= 4) {
                df2_fallback_m1 = true;
                break;
            }
        }
        if (df2_dbg && res.spec_steps > 0) {
            std::fprintf(stderr,
                "[DF2 summary] steps=%llu gen=%zu avg_acc=%.2f (%.2f%%) draft=%.1fms/step verify=%.1fms/step accept=%.1fms/step\n",
                (unsigned long long)res.spec_steps, res.gen_ids.size(),
                double(res.gen_ids.size()) / double(res.spec_steps),
                100.0 * double(res.spec_accepted) / double(res.spec_steps * (B - 1)),
                dbg_draft_ms / double(res.spec_steps),
                dbg_verify_ms / double(res.spec_steps),
                dbg_accept_ms / double(res.spec_steps));
        }
    }
    if (!use_df2 || limit <= 1 || df2_fallback_m1) {
        while (static_cast<int>(res.gen_ids.size()) < limit) {
            const int status = emit_tok(next_tok);
            if (status != 0) break;
            ++res.m1_steps;
            next_tok = engine_.decode_step(next_tok, greedy ? nullptr : logits.data());
            if (!greedy) {
                next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                         params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                         &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                has_pending_lp = params.return_logprobs;
            }
        }
    }
    if (think_budget_hit && !think_switch_done && !res.aborted && static_cast<int>(res.gen_ids.size()) < limit) {
        think_switch_done = true;
        const std::vector<int64_t> switch_ids =
            tok_.encode("<|eom|><|start|>assistant to=user<|message|>", true);
        if (!switch_ids.empty() && engine_.cur_pos() + static_cast<int>(switch_ids.size()) < engine_.max_seq_len()) {
            for (int64_t st : switch_ids) {
                res.gen_ids.push_back(st);
                generated_text += tok_.decode_one(st, false);
                if (on_token && !on_token(st)) {
                    res.aborted = true;
                    res.finish_reason = "abort";
                    break;
                }
            }
            if (!res.aborted) {
                next_tok = engine_.prefill(switch_ids.data(), static_cast<int>(switch_ids.size()),
                                           greedy ? nullptr : logits.data());
                if (!greedy) {
                    next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                             params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                             &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                    has_pending_lp = params.return_logprobs;
                }
                while (static_cast<int>(res.gen_ids.size()) < limit) {
                    const int status = emit_tok(next_tok);
                    if (status != 0) break;
                    ++res.m1_steps;
                    next_tok = engine_.decode_step(next_tok, greedy ? nullptr : logits.data());
                    if (!greedy) {
                        next_tok = sample_logits(logits.data(), vocab_size, params.temperature, params.top_p, params.top_k, rng_state,
                                                 params.min_p, params.repeat_penalty, params.presence_penalty, params.frequency_penalty,
                                                 &res.gen_ids, params.return_logprobs ? &pending_lp : nullptr, params.top_logprobs);
                        has_pending_lp = params.return_logprobs;
                    }
                }
            }
        }
    }
    const auto t3 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    active_busy_.store(false);
    active_phase_.store(0);
    {
        std::lock_guard<std::mutex> slk(stats_mtx_);
        active_snap_.busy = false;
        active_snap_.phase = 0;
        active_snap_.output_tokens = 0;
    }
    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    total_prompt_tokens_ += prompt_ids.size();
    total_prefix_hit_tokens_ += res.prefix_hit;
    total_gen_tokens_ += res.gen_ids.size();
    total_spec_steps_ += res.spec_steps;
    total_spec_accepted_ += res.spec_accepted;
    total_prefill_us_ += static_cast<uint64_t>(res.prefill_ms * 1000.0);
    total_decode_us_ += static_cast<uint64_t>(res.decode_ms * 1000.0);
    {
        const double up_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        const uint64_t min_idx = static_cast<uint64_t>(std::max(0.0, up_s) / 60.0);
        std::lock_guard<std::mutex> lk(stats_mtx_);
        RecentRecord rec;
        rec.id = rid;
        rec.uptime_s = up_s;
        rec.api = "oai";
        rec.session_id = eff_sid;
        rec.in_tokens = prompt_ids.size();
        rec.prefix_hit = res.prefix_hit;
        rec.prefix_miss_reason = res.prefix_miss_reason;
        rec.out_tokens = res.gen_ids.size();
        rec.prefill_ms = res.prefill_ms;
        rec.decode_tps = (res.decode_ms > 0.0) ? (double(res.gen_ids.size()) * 1000.0 / res.decode_ms) : 0.0;
        rec.finish_reason = res.finish_reason;
        last_prefix_miss_reason_ = res.prefix_miss_reason;
        const nlohmann::json ev = {
            {"rid", rid},
            {"in_tokens", rec.in_tokens},
            {"prefix_hit", rec.prefix_hit},
            {"miss_reason", rec.prefix_miss_reason},
            {"out_tokens", rec.out_tokens},
            {"prefill_ms", rec.prefill_ms},
            {"decode_tps", rec.decode_tps},
            {"finish_reason", rec.finish_reason}
        };
        log_ring_.push("request", ev);
        if (http_common::is_json_log_format()) {
            http_common::log_json_event("request", ev);
        }
        recent_records_.push_front(std::move(rec));
        if (recent_records_.size() > 64) recent_records_.pop_back();

        if (history_buckets_.empty() || history_buckets_.back().minute != min_idx) {
            LifetimeBucket b;
            b.minute = min_idx;
            history_buckets_.push_back(b);
            if (history_buckets_.size() > 120) history_buckets_.pop_front();
        }
        auto& cur_b = history_buckets_.back();
        cur_b.reqs += 1;
        cur_b.in_tokens += prompt_ids.size();
        cur_b.prefix_hit += res.prefix_hit;
        cur_b.out_tokens += res.gen_ids.size();
        cur_b.prefill_ms += res.prefill_ms;
        cur_b.decode_ms += res.decode_ms;

        scale_stats_.record(prompt_ids.size(), res.prefix_hit, res.gen_ids.size(),
                            res.prefill_ms, res.decode_ms);

        auto& ss = session_stats_[eff_sid];
        ss.session_id = eff_sid;
        ss.requests += 1;
        ss.prompt_tokens += prompt_ids.size();
        ss.prefix_hit_tokens += res.prefix_hit;
        ss.output_tokens += res.gen_ids.size();
        ss.prefill_ms += res.prefill_ms;
        ss.decode_ms += res.decode_ms;
        ss.spec_steps += res.spec_steps;
        ss.spec_accepted += res.spec_accepted;
        ss.last_uptime_s = up_s;
        {
            const size_t npre = (prompt_ids.size() > res.prefix_hit) ? (prompt_ids.size() - res.prefix_hit) : 0;
            if (res.decode_ms > 0.1 && !res.gen_ids.empty()) {
                ss.decode_tps_samples.push_back(double(res.gen_ids.size()) * 1000.0 / res.decode_ms);
                if (ss.decode_tps_samples.size() > 1024) ss.decode_tps_samples.pop_front();
            }
            if (res.prefill_ms > 0.1 && npre > 0) {
                ss.prefill_tps_samples.push_back(double(npre) * 1000.0 / res.prefill_ms);
                if (ss.prefill_tps_samples.size() > 1024) ss.prefill_tps_samples.pop_front();
            }
            if (res.prefill_ms > 0.0) {
                ss.prefill_ms_samples.push_back(res.prefill_ms);
                if (ss.prefill_ms_samples.size() > 1024) ss.prefill_ms_samples.pop_front();
            }
        }
    }
    return res;
}

void MuseGlimmerHttpServer::run() {
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#endif
    svr_->set_read_timeout(600, 0);
    svr_->set_write_timeout(600, 0);
    svr_->set_keep_alive_timeout(30);
    svr_->set_payload_max_length(64ULL << 20); // 64 MiB JSON body for long contexts

    std::string required_api_key;
    if (const char* ak = std::getenv("NEFON_API_KEY"); ak && ak[0] != 0) {
        required_api_key = ak;
    }

    svr_->set_pre_routing_handler([required_api_key](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        const std::string req_hdrs = req.has_header("Access-Control-Request-Headers")
            ? req.get_header_value("Access-Control-Request-Headers")
            : "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta";
        res.set_header("Access-Control-Allow-Headers", req_hdrs);
        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!required_api_key.empty() && req.path != "/health" && req.path != "/" && req.path != "/ui") {
            const std::string got = extract_req_api_key(req);
            if (!const_time_eq_str(got, required_api_key)) {
                res.status = 401;
                res.set_header("WWW-Authenticate", "Bearer");
                res.set_content(
                    "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}",
                    "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    auto serve_web_ui = [&](const httplib::Request&, httplib::Response& res) {
        const auto html = web_ui_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr_->Get("/", serve_web_ui);
    svr_->Get("/ui", serve_web_ui);
    web_tools::register_web_tool_routes(*svr_, cfg_.web_fetch_enabled, cfg_.web_search_enabled, cfg_.ext_tools_path);

    svr_->Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(engine_.device_id());
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const auto now_stats = std::chrono::steady_clock::now();
        const double uptime_s = std::chrono::duration<double>(now_stats - start_time_).count();

        nlohmann::json recent_arr = nlohmann::json::array();
        nlohmann::json buckets_arr = nlohmann::json::array();
        nlohmann::json sessions_arr = nlohmann::json::array();
        nlohmann::json cur_sess_json = nlohmann::json::object();
        nlohmann::json medians_json = nlohmann::json::object();
        nlohmann::json context_buckets_json = nlohmann::json::array();
        std::string cur_sid;
        ActiveTelemetry act_snap;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            act_snap = active_snap_;
            if (act_snap.busy && active_req_id_.load(std::memory_order_relaxed) == act_snap.req_id) {
                act_snap.output_tokens = std::max(act_snap.output_tokens, active_output_tokens_.load(std::memory_order_relaxed));
            }
            cur_sid = act_snap.busy ? act_snap.session_id
                                    : (last_session_id_.empty() ? active_session_id_ : last_session_id_);
            auto make_sess_json = [](const SessionStats& s) {
                const uint64_t new_tok = (s.prompt_tokens > s.prefix_hit_tokens) ? (s.prompt_tokens - s.prefix_hit_tokens) : 0;
                const double pre_tps = (s.prefill_ms > 0.0 && new_tok > 0) ? (double(new_tok) * 1000.0 / s.prefill_ms) : 0.0;
                const double dec_tps = (s.decode_ms > 0.0 && s.output_tokens > 0) ? (double(s.output_tokens) * 1000.0 / s.decode_ms) : 0.0;
                const double hit_pct = (s.prompt_tokens > 0) ? (100.0 * double(s.prefix_hit_tokens) / double(s.prompt_tokens)) : 0.0;
                const double spec_avg = (s.spec_steps > 0) ? (double(s.spec_accepted) / double(s.spec_steps)) : 0.0;
                return nlohmann::json{
                    {"session_id", s.session_id},
                    {"requests", s.requests},
                    {"prompt_tokens", s.prompt_tokens},
                    {"prefix_hit_tokens", s.prefix_hit_tokens},
                    {"new_prefill_tokens", new_tok},
                    {"output_tokens", s.output_tokens},
                    {"prefill_s", s.prefill_ms / 1000.0},
                    {"decode_s", s.decode_ms / 1000.0},
                    {"avg_prefill_tps", pre_tps},
                    {"avg_decode_tps", dec_tps},
                    {"decode_tps_p50", hf::round1(hf::compute_quantile(s.decode_tps_samples, 0.50))},
                    {"decode_tps_p10", hf::round1(hf::compute_quantile(s.decode_tps_samples, 0.10))},
                    {"decode_tps_p90", hf::round1(hf::compute_quantile(s.decode_tps_samples, 0.90))},
                    {"prefill_tps_p50", hf::round1(hf::compute_quantile(s.prefill_tps_samples, 0.50))},
                    {"prefill_ms_p50", hf::round1(hf::compute_quantile(s.prefill_ms_samples, 0.50))},
                    {"hit_pct", hit_pct},
                    {"spec_steps", s.spec_steps},
                    {"spec_accepted", s.spec_accepted},
                    {"spec_avg", spec_avg},
                    {"last_uptime_s", s.last_uptime_s}
                };
            };
            auto it_cur = session_stats_.find(cur_sid);
            if (it_cur != session_stats_.end()) {
                cur_sess_json = make_sess_json(it_cur->second);
            } else {
                SessionStats empty_ss;
                empty_ss.session_id = cur_sid;
                cur_sess_json = make_sess_json(empty_ss);
            }
            std::vector<const SessionStats*> slist;
            slist.reserve(session_stats_.size());
            for (const auto& kv : session_stats_) slist.push_back(&kv.second);
            std::sort(slist.begin(), slist.end(), [](const SessionStats* a, const SessionStats* b) {
                return a->last_uptime_s > b->last_uptime_s;
            });
            for (size_t i = 0; i < std::min<size_t>(slist.size(), 16); ++i) {
                sessions_arr.push_back(make_sess_json(*slist[i]));
            }
            for (const auto& r : recent_records_) {
                recent_arr.push_back({
                    {"id", r.id},
                    {"uptime_s", r.uptime_s},
                    {"api", r.api},
                    {"session_id", r.session_id},
                    {"in_tokens", r.in_tokens},
                    {"prefix_hit", r.prefix_hit},
                    {"prefix_miss_reason", r.prefix_miss_reason},
                    {"out_tokens", r.out_tokens},
                    {"prefill_ms", r.prefill_ms},
                    {"decode_tps", r.decode_tps},
                    {"finish_reason", r.finish_reason}
                });
            }
            for (const auto& b : history_buckets_) {
                const uint64_t new_tok = (b.in_tokens > b.prefix_hit) ? (b.in_tokens - b.prefix_hit) : 0;
                const double pre_tps = (b.prefill_ms > 0.0 && new_tok > 0) ? (double(new_tok) * 1000.0 / b.prefill_ms) : 0.0;
                const double dec_tps = (b.decode_ms > 0.0 && b.out_tokens > 0) ? (double(b.out_tokens) * 1000.0 / b.decode_ms) : 0.0;
                const double hit_pct = (b.in_tokens > 0) ? (100.0 * double(b.prefix_hit) / double(b.in_tokens)) : 0.0;
                buckets_arr.push_back({
                    {"minute", b.minute},
                    {"reqs", b.reqs},
                    {"in_tokens", b.in_tokens},
                    {"prefix_hit", b.prefix_hit},
                    {"out_tokens", b.out_tokens},
                    {"prefill_tps", pre_tps},
                    {"decode_tps", dec_tps},
                    {"hit_pct", hit_pct}
                });
            }
            medians_json = scale_stats_.medians_json();
            context_buckets_json = scale_stats_.context_buckets_json();
        }
        const int vis_inf = vision_inflight_.load(std::memory_order_acquire);
        const bool eff_busy = act_snap.busy || (vis_inf > 0);
        const char* ph_str = (act_snap.phase == 1) ? "prefill"
                           : ((act_snap.phase == 2) ? "decode"
                           : ((vis_inf > 0) ? "vision" : "idle"));
        double act_elapsed_ms = 0.0;
        if (act_snap.busy) {
            act_elapsed_ms = std::max(0.0, std::chrono::duration<double, std::milli>(now_stats - act_snap.start).count());
        } else if (vis_inf > 0) {
            const int64_t vs_ns = vision_start_ns_.load(std::memory_order_acquire);
            if (vs_ns > 0) {
                const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    now_stats.time_since_epoch()).count();
                act_elapsed_ms = std::max(0.0, double(now_ns - vs_ns) / 1e6);
            }
        }
        const double live_tps = (act_snap.phase == 2 && act_elapsed_ms > 0.0)
            ? (double(act_snap.output_tokens) * 1000.0 / act_elapsed_ms)
            : 0.0;
        const double used_mib = std::round((tot_b - free_b) / 104857.6) / 10.0;
        const double total_mib = std::round(tot_b / 104857.6) / 10.0;
        const double arena_mib = std::round(double(engine_.vram_bytes()) / 104857.6) / 10.0;

        nlohmann::json j = {
            {"engine", "muse-glimmer"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"kv_cache", engine_.fixed_frame_enabled()
                             ? "fixed-frame"
                             : (engine_.use_kvarn_global() ? "kvarn-k4v4" : (engine_.kv_cache_int8() ? "int8" : "fp16"))},
            {"max_seq_len", engine_.max_seq_len()},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"global_kv_tokens", engine_.total_kv_capacity_tokens()},
            {"global_kv_used_tokens", active_kv_used_tokens_.load(std::memory_order_relaxed)},
            {"drafter", (dflash_ && dflash_->is_initialized()) ? "dflash2" : "none"},
            {"vision_enabled", (vision_ != nullptr && vision_->loaded())},
            {"vision_backend", (vision_ != nullptr && vision_->gpu_enabled()) ? "gpu" : "cpu"},
            {"vision_inflight", vis_inf},
            {"photon_enabled", engine_.photon_enabled()},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", eff_busy},
            {"queue_depth", queue_depth_.load(std::memory_order_relaxed) + static_cast<size_t>(std::max(0, vis_inf - (act_snap.busy ? 0 : 1)))},
            {"last_session_id", [&]() { std::lock_guard<std::mutex> lk(stats_mtx_); return last_session_id_; }()},
            {"uptime_s", uptime_s},
            {"active", {
                {"phase", ph_str},
                {"req_id", act_snap.req_id},
                {"session_id", cur_sid},
                {"api", "oai"},
                {"prompt_tokens", act_snap.prompt_tokens},
                {"output_tokens", act_snap.output_tokens},
                {"elapsed_ms", act_elapsed_ms},
                {"live_decode_tps", live_tps},
                {"prefix_hit", act_snap.prefix_hit}
            }},
            {"totals", {
                {"requests", req_count_.load()},
                {"errors", error_count_.load()},
                {"prompt_tokens", total_prompt_tokens_.load()},
                {"prefix_hit_tokens", total_prefix_hit_tokens_.load()},
                {"last_prefix_miss_reason", [&]() { std::lock_guard<std::mutex> lk(stats_mtx_); return last_prefix_miss_reason_; }()},
                {"last_prefix_diff", [&]() { std::lock_guard<std::mutex> lk(stats_mtx_); return last_prefix_diff_snippet_; }()},
                {"output_tokens", total_gen_tokens_.load()},
                {"decode_tokens", total_gen_tokens_.load()},
                {"prefill_s", double(total_prefill_us_.load()) / 1e6},
                {"decode_s", double(total_decode_us_.load()) / 1e6},
                {"spec_steps", total_spec_steps_.load()},
                {"spec_accepted", total_spec_accepted_.load()},
                {"tool_calls", total_tool_calls_.load()}
            }},
            {"vram", {
                {"used_mib", used_mib},
                {"total_mib", total_mib},
                {"arena_mib", arena_mib}
            }},
            {"context", {
                {"seq_len", (active_seq_len_.load(std::memory_order_relaxed) >= 0)
                                ? active_seq_len_.load(std::memory_order_relaxed)
                                : (engine_.fixed_frame_enabled()
                                       ? static_cast<int>(engine_.slot_logical_pos(0))
                                       : engine_.cur_pos())},
                {"max_context", engine_.max_seq_len()}
            }},
            {"host_prefix_cache", {
                {"entries", engine_.host_prefix_cache_count()},
                {"used_mib", std::round(double(engine_.host_prefix_cache_bytes()) / 104857.6) / 10.0},
                {"budget_mib", std::round(double(engine_.host_prefix_budget_bytes()) / 104857.6) / 10.0},
                {"disk_spill_entries", engine_.disk_spill_count()},
                {"disk_spill_used_mib", std::round(double(engine_.disk_spill_used_bytes()) / 104857.6) / 10.0},
                {"disk_spill_budget_mib", std::round(double(engine_.disk_spill_budget_bytes()) / 104857.6) / 10.0}
            }},
            {"bloom_spill", {
                {"enabled", hf::bloom_spill_guard_enabled()},
                {"probes", total_bloom_probes_.load(std::memory_order_relaxed)},
                {"hits", total_bloom_hits_.load(std::memory_order_relaxed)},
                {"false_positives_filtered", total_bloom_fp_filtered_.load(std::memory_order_relaxed)},
                {"escalations", total_bloom_escalations_.load(std::memory_order_relaxed)}
            }},
            {"current_session", cur_sess_json},
            {"sessions", sessions_arr},
            {"recent", recent_arr},
            {"history_buckets", buckets_arr},
            {"medians", medians_json},
            {"context_buckets", context_buckets_json}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/api/queue", [&](const httplib::Request&, httplib::Response& res) {
        const int ph = active_phase_.load();
        const int vis_inf = vision_inflight_.load(std::memory_order_acquire);
        const bool busy_now = active_busy_.load() || (vis_inf > 0);
        const char* ph_str = (ph == 1) ? "prefill" : ((ph == 2) ? "decode" : ((vis_inf > 0) ? "vision" : "idle"));
        std::string sess;
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            sess = last_session_id_;
        }
        nlohmann::json j = {
            {"busy", busy_now},
            {"queue_depth", queue_depth_.load(std::memory_order_relaxed)},
            {"vision_inflight", vis_inf},
            {"active_req_id", active_req_id_.load()},
            {"active_phase", ph_str},
            {"last_session_id", sess}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/api/logs", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {{"events", log_ring_.snapshot()}};
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {
            {"status", "ok"},
            {"model", cfg_.model_id},
            {"arch", "muse-glimmer"},
            {"vision", (vision_ != nullptr && vision_->loaded())},
            {"cur_pos", engine_.cur_pos()},
            {"max_seq_len", engine_.max_seq_len()}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = {
            {"object", "list"},
            {"data", nlohmann::json::array({{
                {"id", cfg_.model_id},
                {"object", "model"},
                {"created", 1735689600},
                {"owned_by", "meta-models"},
                {"max_model_len", engine_.max_seq_len()}
            }})}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr_->Get(R"(/v1/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string req_id = req.matches[1];
        if (req_id != cfg_.model_id) {
            res.status = 404;
            res.set_content(nlohmann::json({{"error", {{"message", "Model not found: " + req_id}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            return;
        }
        nlohmann::json j = {
            {"id", cfg_.model_id},
            {"object", "model"},
            {"created", 1735689600},
            {"owned_by", "meta-models"},
            {"max_model_len", engine_.max_seq_len()},
            {"capabilities", {{"vision", (vision_ != nullptr && vision_->loaded())}, {"tools", true}, {"reasoning", true}}}
        };
        res.set_content(j.dump(), "application/json");
    });

    http_common::register_tokenize_endpoints(*svr_, tok_);

    svr_->Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        std::string body;
        body += "# TYPE nefon_requests_total counter\n";
        body += "nefon_requests_total " + std::to_string(req_count_.load()) + "\n";
        body += "# TYPE nefon_prompt_tokens_total counter\n";
        body += "nefon_prompt_tokens_total " + std::to_string(total_prompt_tokens_.load()) + "\n";
        body += "# TYPE nefon_prefix_hit_tokens_total counter\n";
        body += "nefon_prefix_hit_tokens_total " + std::to_string(total_prefix_hit_tokens_.load()) + "\n";
        body += "# TYPE nefon_tool_calls_total counter\n";
        body += "nefon_tool_calls_total " + std::to_string(total_tool_calls_.load()) + "\n";
        body += "# TYPE nefon_queue_depth gauge\n";
        body += "nefon_queue_depth " + std::to_string(queue_depth_.load(std::memory_order_relaxed)) + "\n";
        body += "# TYPE nefon_gen_tokens_total counter\n";
        body += "nefon_gen_tokens_total " + std::to_string(total_gen_tokens_.load()) + "\n";
        res.set_content(body, "text/plain; version=0.0.4");
    });

    svr_->Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        try {
        if (cfg_.max_queue > 0 &&
            queue_depth_.load(std::memory_order_relaxed) >= static_cast<uint64_t>(cfg_.max_queue)) {
            res.status = 429;
            res.set_header("Retry-After", "2");
            res.set_content(nlohmann::json({{"error", {
                {"type", "rate_limit_error"},
                {"code", "server_busy"},
                {"message", "Server queue is full (max_queue=" + std::to_string(cfg_.max_queue) + "); retry shortly."}
            }}}).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
            return;
        }

        const std::string nc_hdr = req.get_header_value("X-Nefon-No-Cache");
        const bool no_cache = (nc_hdr == "1" || nc_hdr == "true");
        no_cache_req_.store(no_cache, std::memory_order_relaxed);
        const std::string sid = resolve_session_id(req, body);
        if (!no_cache && !sid.empty()) {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            session_switched_.store(!last_session_id_.empty() && last_session_id_ != sid, std::memory_order_relaxed);
            last_session_id_ = sid;
        } else {
            session_switched_.store(false, std::memory_order_relaxed);
        }
        const uint64_t rid = ++req_count_;
        const std::string model = body.value("model", cfg_.model_id);
        const bool stream = body.value("stream", false);
        const nlohmann::json messages = body.value("messages", nlohmann::json::array());
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());
        const std::string effort = resolve_reasoning_effort(body);

        MuseGlimmerGenParams params;
        if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
            params.max_tokens = body["max_completion_tokens"].get<int>();
        } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            params.max_tokens = body["max_tokens"].get<int>();
        }
        params.max_tokens = std::clamp(params.max_tokens, 1, 65536);
        params.think_budget = resolve_think_budget(body, cfg_, effort, params.max_tokens);
        parse_gen_params_common(body, params);
        params.stop_sequences = parse_stop_sequences(body, "stop");

        const bool disable_thinking = resolve_disable_thinking(body, effort);
        std::string prompt_text = format_muse_glimmer_chat_prompt(messages, tools, effort, true);
        prompt_text = apply_response_format_hint(std::move(prompt_text), params);
        if (disable_thinking) {
            prompt_text += " to=user<|message|>";
        }
        std::vector<int64_t> prompt_ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_token_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_token_id());
        }
        std::vector<VisualEmbedSpan> visual_spans;
        try {
            prepare_multimodal_prompt(messages, prompt_ids, visual_spans);
        } catch (const VisualSourceError& e) {
            std::fprintf(stderr, "[MuseGlimmerHttpServer] vision error: %s\n", e.what());
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {
                {"type", "invalid_request_error"},
                {"code", "vision_error"},
                {"message", e.client_message()}
            }}}).dump(), "application/json");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {
                {"type", "invalid_request_error"},
                {"code", "context_length_exceeded"},
                {"message", "Prompt exceeds max_context (" + std::to_string(prompt_ids.size()) + " >= " + std::to_string(engine_.max_seq_len()) + ")"},
                {"prompt_tokens", prompt_ids.size()},
                {"max_context", engine_.max_seq_len()}
            }}}).dump(), "application/json");
            return;
        }
        uint64_t rng = 0x517CC1B727220A95ULL ^ (rid * 0x9E3779B97F4A7C15ULL);
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = body["seed"].get<uint64_t>() | 1ULL;
        }

        if (!stream) {
            if (req.is_connection_closed && req.is_connection_closed()) {
                res.status = 499;
                return;
            }
            const auto gr = run_generation(rid, prompt_ids, params, rng, nullptr, true,
                                          [&req]() { return req.is_connection_closed && req.is_connection_closed(); }, sid, visual_spans);
            std::string raw = tok_.decode(gr.gen_ids, false);
            if (!gr.matched_stop_sequence.empty() && raw.size() >= gr.matched_stop_sequence.size()) {
                raw.resize(raw.size() - gr.matched_stop_sequence.size());
            }
            if (disable_thinking) {
                raw = " to=user<|message|>" + raw;
            }
            const auto parsed = parse_muse_glimmer_response(raw);

            nlohmann::json msg = {{"role", "assistant"}};
            if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
            if (!parsed.tool_calls.empty()) {
                total_tool_calls_.fetch_add(parsed.tool_calls.size());
                msg["content"] = parsed.content.empty() ? nlohmann::json(nullptr) : nlohmann::json(parsed.content);
                msg["tool_calls"] = parsed.tool_calls;
            } else {
                msg["content"] = parsed.content;
            }

            const std::string finish_reason = !parsed.tool_calls.empty() ? "tool_calls" : gr.finish_reason;
            const double prompt_tps = (gr.prefill_ms > 0.0)
                ? (double(prompt_ids.size() - gr.prefix_hit) * 1000.0 / gr.prefill_ms)
                : 0.0;
            const double decode_tps = (gr.decode_ms > 0.0)
                ? (double(gr.gen_ids.size()) * 1000.0 / gr.decode_ms)
                : 0.0;
            nlohmann::json choice0 = {
                {"index", 0},
                {"message", msg},
                {"finish_reason", finish_reason}
            };
            if (params.return_logprobs && !gr.token_logprobs.empty()) {
                nlohmann::json content_lp = nlohmann::json::array();
                for (const auto& entry : gr.token_logprobs) {
                    nlohmann::json top_arr = nlohmann::json::array();
                    for (const auto& tp : entry.top) {
                        top_arr.push_back({{"token", tok_.decode_one(tp.first, false)}, {"logprob", tp.second}});
                    }
                    content_lp.push_back({
                        {"token", tok_.decode_one(entry.token_id, false)},
                        {"logprob", entry.logprob},
                        {"top_logprobs", top_arr}
                    });
                }
                choice0["logprobs"] = {{"content", content_lp}};
            }
            nlohmann::json resp = {
                {"id", "chatcmpl-muse-" + std::to_string(rid)},
                {"object", "chat.completion"},
                {"created", 1735689600},
                {"model", model},
                {"choices", nlohmann::json::array({choice0})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gr.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gr.gen_ids.size()},
                    {"prompt_tokens_details", {{"cached_tokens", gr.prefix_hit}}}
                }},
                {"timings", {
                    {"prompt_ms", gr.prefill_ms},
                    {"prompt_per_second", prompt_tps},
                    {"predicted_ms", gr.decode_ms},
                    {"predicted_per_second", decode_tps},
                    {"spec_steps", gr.spec_steps},
                    {"m1_steps", gr.m1_steps},
                    {"avg_accepted", (gr.spec_steps > 0) ? (double(gr.spec_accepted) / double(gr.spec_steps)) : 0.0},
                    {"prefill_ms", gr.prefill_ms},
                    {"decode_ms", gr.decode_ms},
                    {"decode_tok_per_s", decode_tps}
                }}
            };
            http_common::set_nefon_telemetry_headers(
                res, gr.prefix_hit, gr.prefix_miss_reason, gr.spec_accepted, gr.spec_steps);
            res.set_header("X-Nefon-Spill-Status", gr.spill_status);
            res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, rid, model, prompt_ids, visual_spans, params, rng, sid, disable_thinking](size_t, httplib::DataSink& sink) mutable {
                const std::string cid = "chatcmpl-muse-" + std::to_string(rid);
                {
                    nlohmann::json first = {
                        {"id", cid},
                        {"object", "chat.completion.chunk"},
                        {"created", 1735689600},
                        {"model", model},
                        {"choices", nlohmann::json::array({{
                            {"index", 0},
                            {"delta", {{"role", "assistant"}}},
                            {"finish_reason", nullptr}
                        }})}
                    };
                    const auto s = format_sse_data(first);
                    if (!sink.write(s.data(), s.size())) return false;
                }

                SseStreamBridge bridge;
                bridge.started.store(true, std::memory_order_release);

                std::thread worker([&]() {
                    try {
                        auto push_oai_delta = [&](const nlohmann::json& delta) {
                            nlohmann::json chunk = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", 1735689600},
                                {"model", model},
                                {"choices", nlohmann::json::array({{
                                    {"index", 0},
                                    {"delta", delta},
                                    {"finish_reason", nullptr}
                                }})}
                            };
                            bridge.push(format_sse_data(chunk));
                        };

                        MuseGlimmerStreamCallbacks cbs;
                        cbs.on_reasoning = [&](std::string_view sv) {
                            push_oai_delta({{"reasoning_content", std::string(sv)}});
                        };
                        cbs.on_content = [&](std::string_view sv) {
                            push_oai_delta({{"content", std::string(sv)}});
                        };
                        cbs.on_tool_call_start = [&](size_t idx, const std::string& id, const std::string& name) {
                            push_oai_delta({{"tool_calls", nlohmann::json::array({{
                                {"index", idx},
                                {"id", id},
                                {"type", "function"},
                                {"function", {{"name", name}, {"arguments", ""}}}
                            }})}});
                        };
                        cbs.on_tool_call_args = [&](size_t idx, std::string_view delta) {
                            push_oai_delta({{"tool_calls", nlohmann::json::array({{
                                {"index", idx},
                                {"function", {{"arguments", std::string(delta)}}}
                            }})}});
                        };

                        MuseGlimmerStreamParser parser(std::move(cbs));
                        if (disable_thinking) {
                            parser.feed(" to=user<|message|>");
                        }
                        auto should_abort = [&]() -> bool {
                            return bridge.aborted.load(std::memory_order_acquire) ||
                                   (svr_ && !svr_->is_running());
                        };

                        const auto gr = run_generation(
                            rid, prompt_ids, params, rng,
                            [&](int64_t tok_id) -> bool {
                                if (should_abort()) return false;
                                parser.feed(tok_.decode_one(tok_id, false));
                                return !bridge.aborted.load(std::memory_order_acquire);
                            },
                            true, should_abort, sid, visual_spans);

                        if (!bridge.aborted.load(std::memory_order_acquire)) {
                            parser.finish();
                            if (parser.tool_call_count() > 0) {
                                total_tool_calls_.fetch_add(parser.tool_call_count());
                            }
                            const std::string finish_reason =
                                (parser.tool_call_count() > 0) ? "tool_calls" : gr.finish_reason;
                            nlohmann::json last = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", 1735689600},
                                {"model", model},
                                {"choices", nlohmann::json::array({{
                                    {"index", 0},
                                    {"delta", nlohmann::json::object()},
                                    {"finish_reason", finish_reason}
                                }})},
                                {"usage", {
                                    {"prompt_tokens", prompt_ids.size()},
                                    {"completion_tokens", gr.gen_ids.size()},
                                    {"total_tokens", prompt_ids.size() + gr.gen_ids.size()},
                                    {"prompt_tokens_details", {{"cached_tokens", gr.prefix_hit}}}
                                }}
                            };
                            bridge.push(format_sse_data(last) + "data: [DONE]\n\n");
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/chat/completions stream error: %s\n", e.what());
                    }
                    bridge.finish();
                });

                drain_sse_bridge(
                    sink, bridge,
                    hf::SseKeepAlive::openai_ping_frame(),
                    hf::SseKeepAlive::openai_ping_frame(),
                    2000);
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/chat/completions error: %s\n", e.what());
            res.status = 500;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
        }
    });

    svr_->Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        if (cfg_.max_queue > 0 &&
            queue_depth_.load(std::memory_order_relaxed) >= static_cast<uint64_t>(cfg_.max_queue)) {
            res.status = 429;
            res.set_header("Retry-After", "2");
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {
                {"type", "rate_limit_error"},
                {"message", "Server queue is full (max_queue=" + std::to_string(cfg_.max_queue) + "); retry shortly."}
            }}}).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(),
                            "application/json");
            return;
        }

        const std::string nc_hdr = req.get_header_value("X-Nefon-No-Cache");
        const bool no_cache = (nc_hdr == "1" || nc_hdr == "true");
        no_cache_req_.store(no_cache, std::memory_order_relaxed);
        const std::string sid = resolve_session_id(req, body);
        if (!no_cache && !sid.empty()) {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            session_switched_.store(!last_session_id_.empty() && last_session_id_ != sid, std::memory_order_relaxed);
            last_session_id_ = sid;
        } else {
            session_switched_.store(false, std::memory_order_relaxed);
        }
        const uint64_t rid = ++req_count_;
        const std::string model = body.value("model", cfg_.model_id);
        const bool stream = body.value("stream", false);

        const nlohmann::json oai_msgs = anthropic_to_oai_messages(body);
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());
        const std::string effort = resolve_reasoning_effort(body);

        MuseGlimmerGenParams params;
        params.max_tokens = std::clamp(body.value("max_tokens", 4096), 1, 65536);
        params.think_budget = resolve_think_budget(body, cfg_, effort, params.max_tokens);
        params.temperature = body.value("temperature", 1.0f);
        params.top_p = body.value("top_p", 0.95f);
        params.top_k = body.value("top_k", 64);
        params.stop_sequences = parse_stop_sequences(body, "stop_sequences");

        const bool disable_thinking = resolve_disable_thinking(body, effort);
        std::string prompt_text = format_muse_glimmer_chat_prompt(oai_msgs, tools, effort, true);
        if (disable_thinking) {
            prompt_text += " to=user<|message|>";
        }
        std::vector<int64_t> prompt_ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_token_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_token_id());
        }
        std::vector<VisualEmbedSpan> visual_spans;
        try {
            prepare_multimodal_prompt(oai_msgs, prompt_ids, visual_spans);
        } catch (const VisualSourceError& e) {
            std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/messages vision error: %s\n", e.what());
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {
                {"type", "invalid_request_error"},
                {"message", e.client_message()}
            }}}).dump(), "application/json");
            return;
        }
        if (prompt_ids.empty()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", "Empty prompt"}}}}).dump(), "application/json");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {
                {"type", "invalid_request_error"},
                {"code", "context_length_exceeded"},
                {"message", "Prompt exceeds max_context (" + std::to_string(prompt_ids.size()) + " >= " + std::to_string(engine_.max_seq_len()) + ")"},
                {"prompt_tokens", prompt_ids.size()},
                {"max_context", engine_.max_seq_len()}
            }}}).dump(), "application/json");
            return;
        }
        uint64_t rng = 0x517CC1B727220A95ULL ^ (rid * 0x9E3779B97F4A7C15ULL);

        if (!stream) {
            if (req.is_connection_closed && req.is_connection_closed()) {
                res.status = 499;
                return;
            }
            const auto gr = run_generation(rid, prompt_ids, params, rng, nullptr, true,
                                          [&req]() { return req.is_connection_closed && req.is_connection_closed(); }, sid, visual_spans);
            std::string raw = tok_.decode(gr.gen_ids, false);
            if (disable_thinking) {
                raw = " to=user<|message|>" + raw;
            }
            const auto parsed = parse_muse_glimmer_response(raw);
            if (!parsed.tool_calls.empty()) {
                total_tool_calls_.fetch_add(parsed.tool_calls.size());
            }

            nlohmann::json content = nlohmann::json::array();
            if (!parsed.reasoning_content.empty()) {
                content.push_back({{"type", "thinking"}, {"thinking", parsed.reasoning_content}});
            }
            if (!parsed.content.empty()) {
                content.push_back({{"type", "text"}, {"text", parsed.content}});
            }
            for (const auto& tc : parsed.tool_calls) {
                nlohmann::json inp = nlohmann::json::object();
                try {
                    inp = nlohmann::json::parse(tc["function"]["arguments"].get<std::string>());
                } catch (...) {}
                content.push_back({
                    {"type", "tool_use"},
                    {"id", tc.value("id", "toolu_muse")},
                    {"name", tc["function"].value("name", "")},
                    {"input", inp}
                });
            }
            const std::string stop_reason = !parsed.tool_calls.empty() ? "tool_use"
                                          : (gr.finish_reason == "stop" ? "end_turn" : "max_tokens");

            http_common::set_nefon_telemetry_headers(
                res, gr.prefix_hit, gr.prefix_miss_reason, gr.spec_accepted, gr.spec_steps);
            res.set_header("X-Nefon-Spill-Status", gr.spill_status);

            nlohmann::json resp = {
                {"id", "msg_muse_" + std::to_string(rid)},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model},
                {"content", content},
                {"stop_reason", stop_reason},
                {"stop_sequence", nullptr},
                {"usage", {
                    {"input_tokens", prompt_ids.size()},
                    {"output_tokens", gr.gen_ids.size()},
                    {"cache_read_input_tokens", gr.prefix_hit}
                }}
            };
            res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, rid, model, prompt_ids, visual_spans, params, rng, sid, disable_thinking](size_t, httplib::DataSink& sink) mutable {
                const std::string msg_id = "msg_muse_" + std::to_string(rid);
                // Flush HTTP 200 SSE headers immediately with an SSE comment so clients never stall on prefill
                static constexpr char kInitComment[] = ": ok\n\n";
                if (!sink.write(kInitComment, sizeof(kInitComment) - 1)) return false;

                SseStreamBridge bridge;

                std::thread worker([&]() {
                    try {
                        bool sent_msg_start = false;
                        auto ensure_msg_start = [&](size_t cached_tokens) {
                            if (sent_msg_start) return;
                            sent_msg_start = true;
                            bridge.push(format_anthropic_sse("message_start", {
                                {"type", "message_start"},
                                {"message", {
                                    {"id", msg_id}, {"type", "message"}, {"role", "assistant"},
                                    {"model", model}, {"content", nlohmann::json::array()},
                                    {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                    {"usage", {
                                        {"input_tokens", prompt_ids.size()},
                                        {"cache_read_input_tokens", cached_tokens},
                                        {"output_tokens", 0}
                                    }}
                                }}
                            }));
                            bridge.started.store(true, std::memory_order_release);
                        };

                        enum class BlkKind { None, Thinking, Text, ToolUse };
                        BlkKind cur_blk = BlkKind::None;
                        size_t cur_blk_idx = 0;
                        size_t next_blk_idx = 0;

                        auto close_blk = [&]() {
                            if (cur_blk == BlkKind::None) return;
                            if (cur_blk == BlkKind::Thinking) {
                                bridge.push(format_anthropic_sse("content_block_delta", {
                                    {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                    {"delta", {{"type", "signature_delta"}, {"signature", "hf-local"}}}
                                }));
                            }
                            bridge.push(format_anthropic_sse("content_block_stop", {
                                {"type", "content_block_stop"}, {"index", cur_blk_idx}
                            }));
                            cur_blk = BlkKind::None;
                        };

                        MuseGlimmerStreamCallbacks cbs;
                        cbs.on_reasoning = [&](std::string_view sv) {
                            ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                            if (cur_blk != BlkKind::Thinking) {
                                close_blk();
                                cur_blk_idx = next_blk_idx++;
                                cur_blk = BlkKind::Thinking;
                                bridge.push(format_anthropic_sse("content_block_start", {
                                    {"type", "content_block_start"}, {"index", cur_blk_idx},
                                    {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                                }));
                            }
                            bridge.push(format_anthropic_sse("content_block_delta", {
                                {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                {"delta", {{"type", "thinking_delta"}, {"thinking", std::string(sv)}}}
                            }));
                        };
                        cbs.on_content = [&](std::string_view sv) {
                            ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                            if (cur_blk != BlkKind::Text) {
                                close_blk();
                                cur_blk_idx = next_blk_idx++;
                                cur_blk = BlkKind::Text;
                                bridge.push(format_anthropic_sse("content_block_start", {
                                    {"type", "content_block_start"}, {"index", cur_blk_idx},
                                    {"content_block", {{"type", "text"}, {"text", ""}}}
                                }));
                            }
                            bridge.push(format_anthropic_sse("content_block_delta", {
                                {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                {"delta", {{"type", "text_delta"}, {"text", std::string(sv)}}}
                            }));
                        };
                        cbs.on_tool_call_start = [&](size_t, const std::string& id, const std::string& name) {
                            ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                            close_blk();
                            cur_blk_idx = next_blk_idx++;
                            cur_blk = BlkKind::ToolUse;
                            bridge.push(format_anthropic_sse("content_block_start", {
                                {"type", "content_block_start"}, {"index", cur_blk_idx},
                                {"content_block", {{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", nlohmann::json::object()}}}
                            }));
                        };
                        cbs.on_tool_call_args = [&](size_t, std::string_view delta) {
                            if (cur_blk != BlkKind::ToolUse) return;
                            bridge.push(format_anthropic_sse("content_block_delta", {
                                {"type", "content_block_delta"}, {"index", cur_blk_idx},
                                {"delta", {{"type", "input_json_delta"}, {"partial_json", std::string(delta)}}}
                            }));
                        };
                        cbs.on_tool_call_end = [&](size_t) {
                            if (cur_blk == BlkKind::ToolUse) close_blk();
                        };

                        MuseGlimmerStreamParser parser(std::move(cbs));
                        if (disable_thinking) {
                            parser.feed(" to=user<|message|>");
                        }
                        auto should_abort = [&]() -> bool {
                            return bridge.aborted.load(std::memory_order_acquire) ||
                                   (svr_ && !svr_->is_running());
                        };

                        const auto gr = run_generation(
                            rid, prompt_ids, params, rng,
                            [&](int64_t tok_id) -> bool {
                                if (should_abort()) return false;
                                ensure_msg_start(active_prefix_hit_.load(std::memory_order_relaxed));
                                parser.feed(tok_.decode_one(tok_id, false));
                                return !bridge.aborted.load(std::memory_order_acquire);
                            },
                            true, should_abort, sid, visual_spans);

                        if (!bridge.aborted.load(std::memory_order_acquire)) {
                            ensure_msg_start(gr.prefix_hit);
                            parser.finish();
                            close_blk();
                            if (parser.tool_call_count() > 0) {
                                total_tool_calls_.fetch_add(parser.tool_call_count());
                            }
                            const std::string stop_reason = (parser.tool_call_count() > 0)
                                ? "tool_use"
                                : (gr.finish_reason == "stop" ? "end_turn" : "max_tokens");
                            bridge.push(
                                format_anthropic_sse("message_delta", {
                                    {"type", "message_delta"},
                                    {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                                    {"usage", {{"output_tokens", gr.gen_ids.size()}}}
                                }) +
                                format_anthropic_sse("message_stop", {{"type", "message_stop"}}));
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/messages stream error: %s\n", e.what());
                    }
                    bridge.finish();
                });

                drain_sse_bridge(
                    sink, bridge,
                    hf::SseKeepAlive::openai_ping_frame(),
                    hf::SseKeepAlive::anthropic_ping_frame(),
                    2000);
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    svr_->Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(),
                            "application/json");
            return;
        }
        const nlohmann::json oai_msgs = anthropic_to_oai_messages(body);
        const nlohmann::json tools = body.value("tools", nlohmann::json::array());
        const std::string effort = resolve_reasoning_effort(body);
        const bool disable_thinking = resolve_disable_thinking(body, effort);
        std::string prompt_text = format_muse_glimmer_chat_prompt(oai_msgs, tools, effort, true);
        if (disable_thinking) {
            prompt_text += " to=user<|message|>";
        }
        std::vector<int64_t> ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (ids.empty() || ids[0] != tok_.bos_token_id())) {
            ids.insert(ids.begin(), tok_.bos_token_id());
        }
        res.set_content(nlohmann::json({{"input_tokens", ids.size()}}).dump(), "application/json");
    });

    svr_->Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
            return;
        }
        const std::string nc_hdr = req.get_header_value("X-Nefon-No-Cache");
        const bool no_cache = (nc_hdr == "1" || nc_hdr == "true");
        no_cache_req_.store(no_cache, std::memory_order_relaxed);
        const std::string sid = resolve_session_id(req, body);
        if (!no_cache && !sid.empty()) {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            session_switched_.store(!last_session_id_.empty() && last_session_id_ != sid, std::memory_order_relaxed);
            last_session_id_ = sid;
        } else {
            session_switched_.store(false, std::memory_order_relaxed);
        }
        const uint64_t rid = ++req_count_;
        const std::string model = body.value("model", cfg_.model_id);
        const bool stream = body.value("stream", false);
        std::string prompt_text;
        if (body.contains("prompt") && body["prompt"].is_string()) {
            prompt_text = body["prompt"].get<std::string>();
        }
        MuseGlimmerGenParams params;
        params.max_tokens = std::clamp(body.value("max_tokens", 256), 1, 65536);
        parse_gen_params_common(body, params);
        params.stop_sequences = parse_stop_sequences(body, "stop");

        std::vector<int64_t> prompt_ids = tok_.encode(prompt_text, true);
        if (tok_.bos_token_id() >= 0 && (prompt_ids.empty() || prompt_ids[0] != tok_.bos_token_id())) {
            prompt_ids.insert(prompt_ids.begin(), tok_.bos_token_id());
        }
        if (static_cast<int>(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", {
                {"type", "invalid_request_error"},
                {"code", "context_length_exceeded"},
                {"message", "Prompt exceeds max_context (" + std::to_string(prompt_ids.size()) + " >= " + std::to_string(engine_.max_seq_len()) + ")"},
                {"prompt_tokens", prompt_ids.size()},
                {"max_context", engine_.max_seq_len()}
            }}}).dump(), "application/json");
            return;
        }
        uint64_t rng = 0x517CC1B727220A95ULL ^ (rid * 0x9E3779B97F4A7C15ULL);
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = body["seed"].get<uint64_t>() | 1ULL;
        }

        if (!stream) {
            if (req.is_connection_closed && req.is_connection_closed()) {
                res.status = 499;
                return;
            }
            const auto gr = run_generation(rid, prompt_ids, params, rng, nullptr, true,
                                          [&req]() { return req.is_connection_closed && req.is_connection_closed(); }, sid);
            std::string raw = tok_.decode(gr.gen_ids, false);
            if (!gr.matched_stop_sequence.empty() && raw.size() >= gr.matched_stop_sequence.size()) {
                raw.resize(raw.size() - gr.matched_stop_sequence.size());
            }
            nlohmann::json resp = {
                {"id", "cmpl-muse-" + std::to_string(rid)},
                {"object", "text_completion"},
                {"created", 1735689600},
                {"model", model},
                {"choices", nlohmann::json::array({{
                    {"text", raw},
                    {"index", 0},
                    {"finish_reason", gr.finish_reason}
                }})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gr.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gr.gen_ids.size()}
                }}
            };
            res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
            return;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, rid, model, prompt_ids, params, rng, sid](size_t, httplib::DataSink& sink) mutable {
                const std::string cid = "cmpl-muse-" + std::to_string(rid);
                static constexpr char kInitComment[] = ": ok\n\n";
                if (!sink.write(kInitComment, sizeof(kInitComment) - 1)) return false;

                SseStreamBridge bridge;
                bridge.started.store(true, std::memory_order_release);

                std::thread worker([&]() {
                    try {
                        auto should_abort = [&]() -> bool {
                            return bridge.aborted.load(std::memory_order_acquire) ||
                                   (svr_ && !svr_->is_running());
                        };
                        const auto gr = run_generation(
                            rid, prompt_ids, params, rng,
                            [&](int64_t tok_id) -> bool {
                                if (should_abort()) return false;
                                nlohmann::json chunk = {
                                    {"id", cid},
                                    {"object", "text_completion"},
                                    {"created", 1735689600},
                                    {"model", model},
                                    {"choices", nlohmann::json::array({{
                                        {"text", tok_.decode_one(tok_id, false)},
                                        {"index", 0},
                                        {"finish_reason", nullptr}
                                    }})}
                                };
                                bridge.push(format_sse_data(chunk));
                                return !bridge.aborted.load(std::memory_order_acquire);
                            },
                            true, should_abort, sid);
                        if (!bridge.aborted.load(std::memory_order_acquire)) {
                            nlohmann::json fin = {
                                {"id", cid},
                                {"object", "text_completion"},
                                {"created", 1735689600},
                                {"model", model},
                                {"choices", nlohmann::json::array({{
                                    {"text", ""},
                                    {"index", 0},
                                    {"finish_reason", gr.finish_reason}
                                }})}
                            };
                            bridge.push(format_sse_data(fin) + "data: [DONE]\n\n");
                        }
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] /v1/completions stream error: %s\n", e.what());
                    }
                    bridge.finish();
                });

                drain_sse_bridge(
                    sink, bridge,
                    hf::SseKeepAlive::openai_ping_frame(),
                    hf::SseKeepAlive::openai_ping_frame(),
                    2000);
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    std::atomic<bool> idle_stop{false};
    std::thread idle_th;
    if (cfg_.idle_exit_s > 0) {
        idle_th = std::thread([this, &idle_stop]() {
            while (!idle_stop.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                if (idle_stop.load(std::memory_order_relaxed)) break;
                if (!active_busy_.load(std::memory_order_relaxed) &&
                    queue_depth_.load(std::memory_order_relaxed) == 0) {
                    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
                    const int64_t last_s = last_activity_s_.load(std::memory_order_relaxed);
                    if (last_s > 0 && (now_s - last_s) >= cfg_.idle_exit_s) {
                        std::fprintf(stderr, "[MuseGlimmerHttpServer] Idle for %ds; shutting down cleanly.\n", cfg_.idle_exit_s);
                        svr_->stop();
                        break;
                    }
                }
            }
        });
    }
    std::fprintf(stderr, "[MuseGlimmerHttpServer] Listening on http://%s:%d (model_id='%s')\n",
                 cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr_->listen(cfg_.host, cfg_.port);
    idle_stop.store(true, std::memory_order_relaxed);
    if (idle_th.joinable()) idle_th.join();
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        batch_stop_ = true;
    }
    batch_cv_.notify_all();
    if (batch_thread_.joinable()) {
        batch_thread_.join();
    }
}

} // namespace muse_glimmer
} // namespace hf
