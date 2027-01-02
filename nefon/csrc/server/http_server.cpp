#include "http_server.hpp"
#include "eval_logits.hpp"
#include "photon_prefix_layout.hpp"
#include "tool_schema_index.hpp"
#include "http_common.hpp"
#include "server_helpers.hpp"
#include "think_budget.hpp"
#include "gaad_lite_drafter.hpp"
#include "constrained_decoding_server.hpp"
#ifndef NEFON_VERSION
#define NEFON_VERSION "dev"
#endif
#define CPPHTTPLIB_TCP_NODELAY true
#include "httplib.h"
#include "json.hpp"
#include "web_tools.hpp"
#include "cache_scout.hpp"
#include "prefix_telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <memory>
#include <numeric>
#include <random>
#include <thread>

namespace hf {

namespace {

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t& rng) {
    return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static std::string make_req_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chatcmpl-hf-%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

static std::string make_anthropic_msg_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "msg_hf_%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

// (convert_anthropic_to_openai and parse_anthropic_think_opts are defined
//  in server_helpers.hpp and included above.)

// (parse_anthropic_think_opts is defined in server_helpers.hpp)


static bool has_stop_match(const std::string& text, const std::vector<std::string>& stops, size_t& cut_pos) {
    cut_pos = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (cut_pos == std::string::npos || pos < cut_pos)) {
            cut_pos = pos;
        }
    }
    return cut_pos != std::string::npos;
}

static float json_float_or(const nlohmann::json& obj, const char* key, float def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number()) return it->get<float>();
    return def;
}

static int json_int_or(const nlohmann::json& obj, const char* key, int def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number_integer()) return it->get<int>();
    return def;
}

static inline bool prefix_diff_log_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_PREFIX_DIFF_LOG");
        return s != nullptr && s[0] != '\0' && std::atoi(s) != 0;
    }();
    return enabled;
}

static std::string escape_log_piece(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c >= 0x20 && c < 0x7f) out.push_back(static_cast<char>(c));
        else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(c));
            out += buf;
        }
    }
    return out;
}

// Caller holds gen_mtx_.
static int update_prefix_first_diff(std::vector<int64_t>& last_prompt_tokens,
                                    Hash128& last_prompt_tenant_salt,
                                    std::atomic<int>& last_prefix_first_diff,
                                    const Qwen4Tokenizer& tok,
                                    const std::vector<int64_t>& prompt_ids,
                                    const Hash128& tenant_salt) {
    if (!(last_prompt_tenant_salt == tenant_salt)) {
        last_prompt_tokens.clear();
        last_prompt_tenant_salt = tenant_salt;
    }
    const int first_diff = compute_first_diff_token_idx(last_prompt_tokens, prompt_ids);
    last_prefix_first_diff.store(first_diff, std::memory_order_relaxed);
    last_prompt_tokens = prompt_ids;
    if (first_diff >= 0 && first_diff < static_cast<int>(prompt_ids.size()) - 8 && prefix_diff_log_enabled()) {
        const int n = static_cast<int>(prompt_ids.size());
        const int lo = std::max(0, first_diff - 8);
        const int hi = std::min(n, first_diff + 8);
        std::string win;
        for (int i = lo; i < hi; ++i) {
            if (i > lo) win += ' ';
            const std::string piece = tok.decode_one(prompt_ids[static_cast<size_t>(i)], false);
            const bool cut = piece.size() > 64;
            win += escape_log_piece(cut ? piece.substr(0, 64) : piece);
            if (cut) win += "...";
        }
        std::fprintf(stderr, "[PrefixDiff] first_diff=%d prompt_len=%d window=[%d..%d): %s\n",
                     first_diff, n, lo, hi, win.c_str());
    }
    return first_diff;
}

// Extra prefix-hit headers alongside http_common::set_nefon_telemetry_headers (which already sets X-Nefon-Prefix-Hit).
static void set_prefix_hit_extra_headers(httplib::Response& res, size_t prompt_tokens, int hit) {
    const size_t hit_tokens = hit > 0 ? static_cast<size_t>(hit) : 0;
    res.set_header("X-Nefon-Prefix-Prompt", std::to_string(prompt_tokens));
    res.set_header("X-Nefon-Prefix-Class", prefix_hit_class_name(classify_prefix_hit(prompt_tokens, hit_tokens)));
}

static std::string prefix_hit_log_tag(size_t prompt_tokens, int hit) {
    const size_t hit_tokens = hit > 0 ? static_cast<size_t>(hit) : 0;
    char buf[96];
    std::snprintf(buf, sizeof buf, "hit_pct=%.1f class=%s",
                  prefix_hit_ratio(prompt_tokens, hit_tokens) * 100.0,
                  prefix_hit_class_name(classify_prefix_hit(prompt_tokens, hit_tokens)));
    return std::string(buf);
}

// (ToolCallStreamParser is defined in server_helpers.hpp, included above.)



struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true); }
    ~BusyGuard() { flag.store(false); }
};

// Lets the engine abort a long prefill once the client of the current request is gone.
struct CancelScope {
    HyperFoldEngine& engine;
    CancelScope(HyperFoldEngine& e, std::function<bool()> f) : engine(e) { engine.set_cancel_check(std::move(f)); }
    ~CancelScope() { engine.set_cancel_check(nullptr); }
    CancelScope(const CancelScope&) = delete;
    CancelScope& operator=(const CancelScope&) = delete;
};

// A thinking budget the client asked for in this request: `thinking_budget` (Qwen/DashScope style) or
// Anthropic's `thinking.budget_tokens`. 0 = none given.
static int client_think_budget(const nlohmann::json& body) {
    const nlohmann::json* v = nullptr;
    if (body.contains("thinking_budget")) {
        v = &body["thinking_budget"];
    } else if (body.contains("thinking") && body["thinking"].is_object() && body["thinking"].contains("budget_tokens")) {
        v = &body["thinking"]["budget_tokens"];
    }
    return (v && v->is_number_integer()) ? std::max(0, v->get<int>()) : 0;
}

// Server-side thinking budget: once a request has spent `limit` tokens inside <think> without closing it, a
// closing phrase is forced so the rest of max_tokens goes to the answer / tool call. Without it a long
// reasoning pass hits max_tokens mid-thought and the client sees finish_reason=length with no tool call.
struct ThinkBudget {
    bool in_think = false;
    int limit = 0; // 0 = disabled
    int used = 0;
    int64_t close_id = 0;
    std::vector<int64_t> forced;
    std::vector<int64_t> loop_forced;
    bool fired = false; // force_close ran: the budget cut a reasoning pass short
    bool force_now = false;

    // cfg_budget: server default, >0 fixed token budget, 0 = half of max_tokens, <0 disabled.
    // client_budget: >0 asked for by the request; see think_limit.
    static ThinkBudget make(bool start_in_think, int cfg_budget, int client_budget, int max_tokens, const Qwen4Tokenizer& tok) {
        ThinkBudget b;
        if (!start_in_think) return b;
        b.in_think = true; // tracked even with no limit: `used` feeds the reasoning-token metric
        b.close_id = tok.think_close_id();
        b.loop_forced = tok.tokenize_segment("\n</think>\n", true);
        const int limit = think_limit(cfg_budget, client_budget, max_tokens);
        if (limit <= 0) return b;
        b.limit = limit;
        const char* close_phrase = (max_tokens <= 256)
            ? "\n</think>\n"
            : "\n\nI have reached my thinking budget, so I will stop reasoning here and act on what I have.\n</think>\n\n";
        b.forced = tok.tokenize_segment(close_phrase, true);
        return b;
    }
    void observe(int64_t t) {
        if (!in_think) return;
        if (t == close_id) in_think = false; else ++used;
    }
    bool trigger_loop_exit() {
        if (!in_think || fired || loop_forced.empty()) return false;
        if (forced.empty()) forced = loop_forced;
        force_now = true;
        return true;
    }
    bool due() const { return in_think && (force_now || (limit > 0 && used >= limit)); }

    // `pending` is the last emitted, not yet fed token. Feeds it plus the closing phrase in one pass, emits the
    // phrase, then samples and emits the first token of the answer. Returns false when generation must stop.
    template <class Emit>
    bool force_close(HyperFoldEngine& eng, int64_t& pending, const SamplingParams& sp, uint64_t& step_ctr,
                     int max_ctx, Emit&& emit, const std::vector<int64_t>* extra_after = nullptr) {
        in_think = false;
        fired = true;
        force_now = false;
        std::vector<int64_t> seq;
        seq.reserve(forced.size() + 1 + (extra_after ? extra_after->size() : 0));
        seq.push_back(pending);
        seq.insert(seq.end(), forced.begin(), forced.end());
        if (extra_after) seq.insert(seq.end(), extra_after->begin(), extra_after->end());
        if (eng.seq_len() + static_cast<int>(seq.size()) + 1 > max_ctx) return true; // no headroom; the loop's length check ends the request
        eng.forward_tokens(seq.data(), static_cast<int>(seq.size()), true);
        for (int64_t t : forced) {
            if (!emit(t)) return false;
        }
        if (extra_after) {
            for (int64_t t : *extra_after) {
                if (!emit(t)) return false;
            }
        }
        pending = eng.sample_token_gpu(sp, step_ctr++);
        return emit(pending);
    }
};

// Forces `<tool_call>\n<function=...>` right after `</think>` when tool_choice is required/named
// and thinking is active. While waiting for `</think>`, speculative decoding is paused so `</think>`
// always lands as a single uncommitted `pending` token.
struct ToolChoiceForce {
    bool waiting_close = false;
    bool triggered = false;
    int64_t close_id = 0;
    std::vector<int64_t> tokens;

    static ToolChoiceForce make(bool start_in_think,
                                const std::vector<int64_t>& forced_ids,
                                const Qwen4Tokenizer& tok) {
        ToolChoiceForce f;
        if (start_in_think && !forced_ids.empty()) {
            f.waiting_close = true;
            f.close_id = tok.think_close_id();
            f.tokens = forced_ids;
        }
        return f;
    }

    bool active() const { return waiting_close; }
    bool due() const { return triggered; }
    // Boundary token for GaaD-lite spec verify: while waiting for `</think>`,
    // the engine truncates the accepted prefix right after this token before
    // committing KV/GDN state, so the following force_tool.inject() runs in
    // the exact position (closing token as uncommitted pending). -1 = no bound.
    int64_t stop_token() const { return waiting_close ? close_id : -1; }

    void observe(int64_t tok_id) {
        if (waiting_close && tok_id == close_id) {
            waiting_close = false;
            triggered = true;
        }
    }

    const std::vector<int64_t>* consume_for_think_close() {
        if (!waiting_close) return nullptr;
        waiting_close = false;
        triggered = false;
        return &tokens;
    }

    template <class Emit>
    bool inject(HyperFoldEngine& eng, int64_t& pending, const SamplingParams& sp, uint64_t& step_ctr,
                int max_ctx, Emit&& emit) {
        triggered = false;
        if (tokens.empty()) return true;
        std::vector<int64_t> seq;
        seq.reserve(tokens.size() + 1);
        seq.push_back(pending);
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        if (eng.seq_len() + static_cast<int>(seq.size()) + 1 > max_ctx) return true;
        eng.forward_tokens(seq.data(), static_cast<int>(seq.size()), true);
        for (int64_t t : tokens) {
            if (!emit(t)) return false;
        }
        pending = eng.sample_token_gpu(sp, step_ctr++);
        return emit(pending);
    }
};

// Build the per-request GaaD-lite XML jump-forward drafter. Disabled when the
// runtime toggle is off, tools are empty, or no tool schema is available.
static GaaDLiteDrafter make_gaad_drafter(const Qwen4Tokenizer& tok,
                                         const nlohmann::json& tools,
                                         const ToolChoiceSpec& tool_choice,
                                         bool enabled) {
    if (!enabled || !tools.is_array() || tools.empty()) return GaaDLiteDrafter{};
    std::string forced_name;
    if (tool_choice.mode == ToolChoiceMode::Named) forced_name = tool_choice.function_name;
    return GaaDLiteDrafter(
        GaaDLiteDrafter::extract_tools(tools),
        [&tok](const std::string& text) -> std::vector<int> {
            const std::vector<int64_t> ids = tok.tokenize_segment(text, /*allow_special=*/true);
            return std::vector<int>(ids.begin(), ids.end());
        },
        std::move(forced_name));
}

struct VisualOverrideGuard {
    HyperFoldEngine& eng;
    bool active = false;
    explicit VisualOverrideGuard(HyperFoldEngine& e) : eng(e) {}
    void arm() { active = true; }
    void clear() {
        if (active) {
            eng.clear_visual_embedding_override();
            eng.clear_mrope_positions();
            active = false;
        }
    }
    ~VisualOverrideGuard() { clear(); }
};

// A request carries image/video blocks but this server has no vision tower.
struct VisionUnavailable {};

// Error body for a rejected visual input. `client_message` never contains host
// paths, tool names or decoder output.
void respond_invalid_visual(httplib::Response& res, const std::string& client_message,
                             const std::string& code, bool is_anthropic) {
    if (is_anthropic) {
        res.set_content(nlohmann::json{
            {"type", "error"},
            {"error", {{"type", "invalid_request_error"}, {"message", client_message}}}
        }.dump(), "application/json");
    } else {
        res.set_content(nlohmann::json{{"error", {
            {"message", client_message},
            {"type", "invalid_request_error"},
            {"param", "messages"},
            {"code", code}
        }}}.dump(), "application/json");
    }
}

} // namespace

OpenAiHttpServer::OpenAiHttpServer(HyperFoldEngine& engine,
                                   const Qwen4Tokenizer& tokenizer,
                                   const ServerConfig& cfg)
    : engine_(engine), tok_(tokenizer), chat_(tokenizer), cfg_(cfg) {
    // Eagerly load the vision tower when a model directory is provided so the
    // first multimodal request doesn't pay the weight-load cost. Failure is
    // non-fatal for text traffic: the server keeps serving, and a request that
    // carries image/video blocks is answered with HTTP 400 (vision_unavailable)
    // instead of running bare placeholder tokens through a text-only model.
    if (cfg_.vision_enabled && !cfg_.model_dir.empty()) {
        try {
            vision_ = std::make_unique<VisionTower>();
            vision_->load_from_model_dir(cfg_.model_dir);
            if (static_cast<int>(vision_->config().out_hidden_size) != ModelConfig::HIDDEN_SIZE) {
                throw std::runtime_error("vision out_hidden_size " +
                                         std::to_string(vision_->config().out_hidden_size) +
                                         " != language hidden size " +
                                         std::to_string(ModelConfig::HIDDEN_SIZE));
            }
            std::fprintf(stderr, "[nefon-serve] vision tower loaded from %s\n",
                         cfg_.model_dir.c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "[nefon-serve] vision tower load failed (%s); "
                         "image/video requests will be rejected with HTTP 400\n",
                         e.what());
            vision_.reset();
        }
    }

    if (!cfg_.memory_acl.empty()) {
        lsa_auth_.load_from_file(cfg_.memory_acl);
        std::fprintf(stderr, "[nefon-serve] LSA auth ACL loaded (%zu principals) from %s\n",
                     lsa_auth_.num_principals(), cfg_.memory_acl.c_str());
    }
    if (!cfg_.memory_dir.empty()) {
        lsa_memory_ = std::make_unique<LsaMemoryBank>(cfg_.memory_dir);
        std::fprintf(stderr, "[nefon-serve] PHOTON-LSA Memory Bank mounted at %s\n",
                     cfg_.memory_dir.c_str());
    }
}

// Time spent decoding and embedding the images/video of a request, for the request
// log and the "timings" object: " visual=NNNms", or empty for text-only requests.
std::string visual_ms_tag(bool has_visuals, double visual_ms) {
    if (!has_visuals) return {};
    return " visual=" + std::to_string(static_cast<long long>(visual_ms + 0.5)) + "ms";
}

bool OpenAiHttpServer::prepare_visuals(const nlohmann::json& messages,
                                       nlohmann::json& out_messages,
                                       std::vector<float>& out_rows,
                                       std::vector<VisualGrid>& out_grids) const {
    if (!messages.is_array() || !vision_ || !vision_->loaded()) return false;

    VideoDecodeOptions dopts; // defaults: 16 frames, 60 s decode timeout
    dopts.max_pixels = cfg_.vision_max_pixels;
    dopts.min_pixels = cfg_.vision_min_pixels;
    dopts.video_target_side = cfg_.vision_video_side;
    dopts.sample_fps = cfg_.vision_video_fps;
    dopts.sources.allow_http = cfg_.vision_allow_http;
    dopts.sources.allow_local_file = cfg_.vision_allow_local_files;
    const size_t n_visual = count_visual_blocks(messages);
    if (static_cast<int>(n_visual) > cfg_.vision_max_attachments)
        throw VisualSourceError("too many images/videos in one request",
                                "request carries " + std::to_string(n_visual) +
                                    " visual blocks; the server cap is " +
                                    std::to_string(cfg_.vision_max_attachments));

    const VisualPreprocessConfig pcfg;   // Qwen4 preprocessor defaults
    const size_t H = vision_->config().out_hidden_size;

    bool any = false;
    out_messages = messages;  // deep copy
    for (auto& m : out_messages) {
        if (!m.is_object() || !m.contains("content")) continue;
        // The chat template emits pad tokens in user turns only. A visual block in any
        // other role would be embedded but never placed, which used to surface as a 500
        // "pad/embedding count mismatch"; it is a client error.
        const bool user_turn = m.value("role", "user") == "user";
        auto& content = m["content"];
        if (!content.is_array()) continue;
        for (auto& part : content) {
            if (!part.is_object()) continue;
            const std::string t = part.value("type", "");
            if (t == "nefon_visual_placeholder") {
                // Sanitize any client-supplied internal marker back to plain text.
                part["type"] = "text";
                continue;
            }
            VisualKind kind;
            if (t == "image" || t == "image_url") kind = VisualKind::Image;
            else if (t == "video" || t == "video_url") kind = VisualKind::Video;
            else continue;
            if (!user_turn)
                throw VisualSourceError("images and videos are only allowed in user messages",
                                        std::string("a content block of type '") + t + "' appears in a '" +
                                            m.value("role", "") + "' message");

            const std::string source = resolve_visual_source(part, kind);
            if (source.empty()) {
                throw VisualSourceError("image/video block has no usable source",
                                        std::string("content block of type '") + t +
                                            "' carries neither image_url/video_url url nor a base64 source");
            }
            any = true;

            VisualAttachment att;
            att.kind = kind;
            att.source = source;

            // NEFON_VISION_DEBUG=1: per-attachment breakdown of the visual time.
            const bool vdbg = std::getenv("NEFON_VISION_DEBUG") != nullptr;
            const auto td0 = std::chrono::steady_clock::now();
            VideoClip clip;
            if (kind == VisualKind::Image) {
                clip.kind = VisualKind::Image;
                clip.source = source;
                clip.frames.push_back(load_image(source, dopts, pcfg));
            } else {
                clip = decode_video(source, dopts, pcfg);
            }
            const auto td1 = std::chrono::steady_clock::now();
            const auto pp = preprocess_clip(clip, pcfg);
            const auto plan = plan_visual_tokens(clip, pcfg);
            const auto td2 = std::chrono::steady_clock::now();
            if (vdbg) {
                std::fprintf(stderr, "[Vision] %s: decode %.0f ms, preprocess+plan %.0f ms, %d frames %dx%d\n",
                             kind == VisualKind::Image ? "image" : "video",
                             std::chrono::duration<double, std::milli>(td1 - td0).count(),
                             std::chrono::duration<double, std::milli>(td2 - td1).count(),
                             static_cast<int>(clip.frames.size()), pp.width, pp.height);
            }
            {
                VisualGrid g;
                g.groups = (kind == VisualKind::Image) ? 1 : pp.temporal_patches;
                g.height = pp.height / (pcfg.patch_size * pcfg.merge_size);
                g.width = pp.width / (pcfg.patch_size * pcfg.merge_size);
                out_grids.push_back(g);
            }
            auto rows = vision_->embed(pp);

            // Sanity: rows must equal pads * HIDDEN before we splice them in.
            const int pads = (kind == VisualKind::Image) ? plan.n_image_pads : plan.n_video_pads;
            if (static_cast<int>(rows.size()) != pads * static_cast<int>(H)) {
                throw std::runtime_error("vision embedding row/pad count mismatch (" +
                                         std::to_string(rows.size()) + " vs " +
                                         std::to_string(pads) + "*" + std::to_string(H) + ")");
            }
            out_rows.insert(out_rows.end(), rows.begin(), rows.end());

            // Replace the block with an explicit visual placeholder marker so
            // the chat encoder tokenizes ONLY vision control tokens as special
            // while keeping adjacent user text safe (allow_special=false).
            part = {{"type", "nefon_visual_placeholder"}, {"text", build_visual_placeholder(att, plan)}};
        }
    }
    return any;
}

void OpenAiHttpServer::apply_visual_override(const std::vector<int64_t>& prompt_ids,
                                             const std::vector<float>& visual_rows,
                                             const std::vector<VisualGrid>& grids) const {
    if (!vision_ || !vision_->loaded()) {
        throw std::runtime_error("apply_visual_override called without loaded vision tower");
    }
    const int64_t image_pad = tok_.special_token_id("<|image_pad|>");
    const int64_t video_pad = tok_.special_token_id("<|video_pad|>");
    const size_t H = vision_->config().out_hidden_size;
    // Count pad tokens to validate the embedding row count. Pads are matched by
    // TOKEN ID inside the DMA (not by position), so chunked prefill can't desync
    // them; rows are consumed in order via a persistent cursor.
    size_t pads = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (prompt_ids[i] == image_pad || prompt_ids[i] == video_pad) ++pads;
    }
    if (pads * H != visual_rows.size()) {
        throw std::runtime_error("visual pad/embedding count mismatch: " +
                                 std::to_string(pads) + " pads vs " +
                                 std::to_string(visual_rows.size() / H) + " embedding rows");
    }
    // Interleaved-MRoPE: image/video tokens carry (t, h, w) grid positions, not slot positions.
    std::vector<int32_t> pos3;
    if (!build_mrope_positions(prompt_ids, image_pad, video_pad, grids, pos3))
        throw std::runtime_error("visual pad/grid layout mismatch (" + std::to_string(prompt_ids.size()) +
                                 " prompt tokens, " + std::to_string(grids.size()) + " visual grids)");
    engine_.set_visual_embedding_override(image_pad, video_pad, visual_rows);
    engine_.set_mrope_positions(pos3);
}

int64_t OpenAiHttpServer::sample_token_from_logits(
    const std::vector<float>& logits,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state
) const {
    const int V = static_cast<int>(logits.size());
    if (temperature <= 1e-5f) {
        return static_cast<int64_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    // Fast Top-K partial sort (default top_k = 64 if unset, avoiding full 248K sort on CPU!)
    const int k = (top_k > 0 && top_k < V) ? top_k : std::min(128, V);
    std::vector<std::pair<float, int>> cand;
    cand.reserve(static_cast<size_t>(k) + 1);

    // Track threshold to skip 99.9% of 248K tokens in O(V)
    float min_in_heap = -1e30f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if (static_cast<int>(cand.size()) < k) {
            cand.emplace_back(v, i);
            if (static_cast<int>(cand.size()) == k) {
                std::make_heap(cand.begin(), cand.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
                min_in_heap = cand.front().first;
            }
        } else if (v > min_in_heap) {
            std::pop_heap(cand.begin(), cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.back() = {v, i};
            std::push_heap(cand.begin(), cand.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });
            min_in_heap = cand.front().first;
        }
    }

    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / temperature;
    const float max_v = cand[0].first;
    double sum_p = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>((cand[i].first - max_v) * inv_t));
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;

    // Nucleus top-p cutoff
    size_t keep = cand.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    double renorm = 0.0;
    for (size_t i = 0; i < keep; ++i) renorm += probs[i];
    double r = uniform01(rng_state) * renorm;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return static_cast<int64_t>(cand[i].second);
    }
    return static_cast<int64_t>(cand[keep - 1].second);
}

MoeCacheHealthInfo OpenAiHttpServer::snapshot_moe_cache_health() {
    MoeCacheHealthInfo info{};
    if (!engine_.moe_cache_enabled()) return info;
    info.enabled   = true;
    info.zero_copy = engine_.moe_cache_zero_copy();
    info.slots     = engine_.moe_cache_slots();
    info.vram_mib  = engine_.moe_cache_vram_mib();
    MoeCacheStats st{};
    {
        std::unique_lock<std::mutex> glk(gen_mtx_, std::try_to_lock);
        if (glk.owns_lock()) {
            st = engine_.moe_cache_stats();
            std::lock_guard<std::mutex> slk(moe_stats_mtx_);
            last_moe_stats_ = st;
        } else {
            std::lock_guard<std::mutex> slk(moe_stats_mtx_);
            st = last_moe_stats_;
        }
    }
    info.total_hits       = st.total_hits;
    info.total_misses     = st.total_misses;
    info.total_fill_bytes = st.total_bytes_h2d;
    info.total_tokens     = stats_.prompt_tokens.load() + stats_.output_tokens.load();
    return info;
}

void OpenAiHttpServer::record_request(size_t in, int hit, int out, double prefill_ms, double decode_ms,
                                      int spec_steps, int spec_accepted, int m1_steps,
                                      const std::string& reason, bool think_forced, int reasoning,
                                      uint64_t req_id, const char* api, bool stream) {
    ++stats_.completed;
    // out == 0: the client was gone when the first token was ready (the prefill still ran in full).
    if (out == 0) ++stats_.zero_output;
    stats_.prompt_tokens += in;
    const size_t hit_tokens = hit > 0 ? static_cast<size_t>(hit) : 0;
    stats_.record(in, hit_tokens);
    stats_.output_tokens += out;
    stats_.reasoning_tokens += reasoning;
    stats_.prefill_us += static_cast<uint64_t>(prefill_ms * 1000.0);
    // Same definition as the per-request dec tok/s: the first token belongs to the prefill.
    if (out > 1) {
        stats_.decode_us += static_cast<uint64_t>(decode_ms * 1000.0);
        stats_.decode_tokens += out - 1;
    }
    stats_.spec_steps += spec_steps;
    stats_.spec_accepted += spec_accepted;
    stats_.m1_steps += m1_steps;
    if (think_forced) ++stats_.think_forced;
    {
        std::lock_guard<std::mutex> lk(finish_mtx_);
        ++finish_[reason];
    }
    LiveTelemetry::RequestRecord rec;
    rec.id = req_id;
    rec.api = api ? api : "openai";
    rec.in_tokens = in;
    rec.prefix_hit = hit_tokens;
    rec.out_tokens = out > 0 ? static_cast<size_t>(out) : 0;
    rec.prefill_ms = prefill_ms;
    rec.decode_ms = decode_ms;
    rec.spec_steps = spec_steps;
    rec.spec_accepted = spec_accepted;
    rec.finish_reason = reason;
    rec.stream = stream;
    telemetry_.record_history(std::move(rec));
    last_activity_s_.store(static_cast<int64_t>(std::time(nullptr)), std::memory_order_relaxed);
    spill_dirty_.store(true, std::memory_order_relaxed);
}

void OpenAiHttpServer::stop() {
    stop_requested_.store(true, std::memory_order_relaxed);
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

struct BatchJob {
    std::vector<int64_t> prompt_ids;
    int system_prefix_len = 0;
    int prefix_first_diff = -1;
    Hash128 tenant_salt{};
    SamplingParams sp{};
    int max_tokens = 256;
    bool has_explicit_seed = false;
    bool is_anthropic = false;
    uint64_t rseq = 0;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<int64_t> token_q;
    bool prefill_done = false;
    int  restored_tokens = 0;
    double prefill_ms = 0.0;
    bool done = false;
    bool cancelled_by_engine = false;
    std::string error_msg;
    int spec_steps = 0;
    int spec_accepted = 0;
    int m1_steps = 0;
    int batch_steps = 0;

    std::atomic<bool> cancel{false};

    bool pop_next(int64_t& out_tok) {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() { return !token_q.empty() || done; });
        if (!token_q.empty()) {
            out_tok = token_q.front();
            token_q.pop_front();
            return true;
        }
        if (cancelled_by_engine) throw RequestCancelled();
        if (!error_msg.empty()) throw std::runtime_error(error_msg);
        return false;
    }
};

struct OpenAiHttpServer::BatchScheduler {
    OpenAiHttpServer& owner;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::shared_ptr<BatchJob>> pending;
    bool stop_flag = false;
    std::thread worker;

    struct ActiveSlot {
        int slot = 0;
        std::shared_ptr<BatchJob> job;
        bool prefilling = false;
        int prefill_offset = 0;
        int restored_tokens = 0;
        Hash128 cur_hash{};
        std::chrono::steady_clock::time_point t_prefill_start;
        int64_t pending_tok = 0;
        uint64_t step_ctr = 1;
        int emitted = 0;
        bool was_batched = false;
        AdaptiveSpecController spec;
        int spec_bucket = 0;
    };

    explicit BatchScheduler(OpenAiHttpServer& o) : owner(o) {}

    ~BatchScheduler() { stop_and_join(); }

    void start() {
        stop_flag = false;
        worker = std::thread([this]() { loop(); });
    }

    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_flag = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    void submit(std::shared_ptr<BatchJob> job) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            pending.push_back(std::move(job));
        }
        cv.notify_one();
    }

    void wake() { cv.notify_all(); }

    void finish_job(const std::shared_ptr<BatchJob>& job, bool cancelled, const std::string& err = {}) {
        std::lock_guard<std::mutex> jlk(job->mtx);
        if (cancelled) job->cancelled_by_engine = true;
        if (!err.empty()) job->error_msg = err;
        job->done = true;
        job->cv.notify_all();
    }

    void loop() {
        (void)cudaSetDevice(owner.cfg_.device_id);
        const int max_slots = owner.engine_.max_batch_slots();
        const int slot_cap  = owner.engine_.slot_kv_cap();
        int prefill_chunk_cap = 512;
        bool prefill_chunk_cap_explicit = false;
        if (const char* pc = std::getenv("NEFON_QWEN4_BATCH_PREFILL_CHUNK"); pc && pc[0] != '\0') {
            prefill_chunk_cap = std::max(64, std::atoi(pc));
            prefill_chunk_cap_explicit = true;
        }
        int spec_burst_cap = 6;
        if (const char* sb = std::getenv("NEFON_QWEN4_BATCH_SPEC_BURST"); sb && sb[0] != '\0') {
            spec_burst_cap = std::clamp(std::atoi(sb), 1, 32);
        }
        int decode_burst_cap = 10;
        if (const char* db = std::getenv("NEFON_QWEN4_BATCH_DECODE_BURST"); db && db[0] != '\0') {
            decode_burst_cap = std::clamp(std::atoi(db), 1, 64);
        }
        const bool allow_prefill_srpt = (std::getenv("NEFON_NO_PREFILL_SRPT") == nullptr);
        const bool allow_chunked_prefill = (std::getenv("NEFON_NO_CHUNKED_PREFILL") == nullptr);
        auto has_pending_jobs = [&]() -> bool {
            std::lock_guard<std::mutex> lk(mtx);
            return !pending.empty();
        };
        std::vector<ActiveSlot> active;
        std::vector<bool> slot_used(static_cast<size_t>(max_slots), false);

        auto pick_free_slot = [&]() -> int {
            for (int s = 0; s < max_slots; ++s) {
                if (!slot_used[static_cast<size_t>(s)]) return s;
            }
            return -1;
        };

        auto evict_idx = [&](size_t idx, bool cancelled = false, const std::string& err = {}) {
            auto& a = active[idx];
            {
                std::lock_guard<std::mutex> jlk(a.job->mtx);
                a.job->spec_steps    = a.spec.total_spec_steps;
                a.job->spec_accepted = a.spec.total_accepted;
                a.job->m1_steps      = a.spec.total_m1_steps;
                if (cancelled) a.job->cancelled_by_engine = true;
                if (!err.empty()) a.job->error_msg = err;
                a.job->done = true;
                a.job->cv.notify_all();
            }
            if (!a.was_batched && a.spec.m1_seeded) {
                owner.calibrated_m1_ms_[a.spec_bucket] = a.spec.m1_ms_per_tok;
            }
            owner.engine_.release_slot_pages(a.slot);
            slot_used[static_cast<size_t>(a.slot)] = false;
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(idx));
        };

        auto shared_prefix_len = [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) -> int {
            const size_t lim = std::min(a.size(), b.size());
            if (lim <= 1) return 0;
            // Strictly leave at least 1 trailing token in both prompts so every job computes its own logits!
            const size_t max_l = lim - 1;
            size_t i = 0;
            while (i < max_l && a[i] == b[i]) ++i;
            return static_cast<int>(i);
        };

        for (;;) {
            // Wait for work when idle (do not hold gen_mtx_ while idle!)
            if (active.empty()) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() {
                    return stop_flag || (!pending.empty() && owner.exclusive_waiters_.load(std::memory_order_acquire) == 0);
                });
                if (stop_flag && pending.empty()) break;
                if (pending.empty()) continue;
            }

            // Hold gen_mtx_ for the duration of an active batch; release when active drains
            std::unique_lock<std::mutex> glk(owner.gen_mtx_);
            BusyGuard bg(owner.busy_);

            while (true) {
                // 1. Evict cancelled active jobs
                for (size_t i = active.size(); i-- > 0;) {
                    auto& a = active[i];
                    if (a.job->cancel.load(std::memory_order_acquire)) {
                        evict_idx(i, false);
                    }
                }

                // 2. Admit pending jobs into free slots (stop admitting once an exclusive waiter arrives)
                while (static_cast<int>(active.size()) < max_slots) {
                    if (owner.exclusive_waiters_.load(std::memory_order_acquire) > 0) break;

                    // 2a. Issue #35 Shared-Prefix CoW Micro-Batch Admission:
                    //     When >= 2 pending jobs share a prefix >= 256 tokens (same tenant_salt),
                    //     prefill the common prefix ONCE on parent_slot and instant-fork via CoW
                    //     (zero-copy refcounted 256-tok KV pages + <0.2ms D2D GDN state copy)!
                    if (owner.engine_.cow_paged_kv_enabled() &&
                        static_cast<int>(active.size()) + 2 <= max_slots) {
                        const int avail_slots = max_slots - static_cast<int>(active.size());
                        std::vector<std::shared_ptr<BatchJob>> cow_group;
                        int group_lcp = 0;
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            while (!pending.empty() && pending.front()->cancel.load(std::memory_order_acquire)) {
                                finish_job(pending.front(), false);
                                pending.pop_front();
                            }
                            if (pending.size() >= 2) {
                                const auto& anchor = pending.front();
                                int lcp = static_cast<int>(anchor->prompt_ids.size()) - 1;
                                std::vector<size_t> matched_idx;
                                matched_idx.push_back(0);
                                for (size_t i = 1; i < pending.size() && static_cast<int>(matched_idx.size()) < avail_slots; ++i) {
                                    const auto& cand = pending[i];
                                    if (cand->cancel.load(std::memory_order_acquire)) continue;
                                    if (cand->tenant_salt != anchor->tenant_salt) continue;
                                    const int cur_lcp = std::min(lcp, shared_prefix_len(anchor->prompt_ids, cand->prompt_ids));
                                    if (cur_lcp >= CowPagePool::PAGE_SIZE &&
                                        static_cast<int>(cand->prompt_ids.size()) <= slot_cap) {
                                        lcp = cur_lcp;
                                        matched_idx.push_back(i);
                                    }
                                }
                                if (matched_idx.size() >= 2 && lcp >= CowPagePool::PAGE_SIZE &&
                                    static_cast<int>(anchor->prompt_ids.size()) <= slot_cap) {
                                    group_lcp = lcp;
                                    cow_group.reserve(matched_idx.size());
                                    for (size_t idx : matched_idx) cow_group.push_back(pending[idx]);
                                    for (size_t k = matched_idx.size(); k-- > 0;) {
                                        pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(matched_idx[k]));
                                    }
                                }
                            }
                        }
                        if (cow_group.size() >= 2 && group_lcp >= CowPagePool::PAGE_SIZE) {
                            const int G = static_cast<int>(cow_group.size());
                            std::vector<int> g_slots;
                            g_slots.reserve(static_cast<size_t>(G));
                            for (int k = 0; k < G; ++k) {
                                int fs = pick_free_slot();
                                if (fs < 0) break;
                                slot_used[static_cast<size_t>(fs)] = true;
                                g_slots.push_back(fs);
                            }
                            if (static_cast<int>(g_slots.size()) == G) {
                                auto tp0 = std::chrono::steady_clock::now();
                                const int parent_slot = g_slots[0];
                                auto& pjob = cow_group[0];
                                try {
                                    CancelScope cancel(owner.engine_, [pjob]() {
                                        return pjob->cancel.load(std::memory_order_acquire);
                                    });
                                    Hash128 p_hash{};
                                    int restored = 0;
                                    for (auto& act : active) {
                                        if (act.job->tenant_salt != pjob->tenant_salt) continue;
                                        const int alcp = shared_prefix_len(act.job->prompt_ids, pjob->prompt_ids);
                                        const int act_len = owner.engine_.slot_seq_len(act.slot);
                                        const int eff_lcp = std::min({alcp, group_lcp, act_len});
                                        if (eff_lcp >= PrefixRingCache::BLOCK_TOKENS) {
                                            int fk = owner.engine_.fork_slot_cow_from_ring_prefix(
                                                act.slot, parent_slot, pjob->prompt_ids.data(), eff_lcp,
                                                pjob->system_prefix_len, pjob->tenant_salt, p_hash);
                                            if (fk > 0) {
                                                restored = fk;
                                                act.was_batched = true;
                                                owner.stats_.cow_forks.fetch_add(1, std::memory_order_relaxed);
                                                owner.stats_.cow_shared_tokens.fetch_add(static_cast<uint64_t>(fk), std::memory_order_relaxed);
                                                break;
                                            }
                                        }
                                    }
                                    if (restored == 0) {
                                        restored = owner.engine_.begin_slot_prefill_with_prefix_cache(
                                            parent_slot, pjob->prompt_ids.data(),
                                            group_lcp + 1, pjob->system_prefix_len, pjob->tenant_salt, p_hash);
                                        if (restored > group_lcp) {
                                            restored = 0;
                                            owner.engine_.reset_slot(parent_slot);
                                            p_hash = Hash128{};
                                        }
                                    }
                                    int pos = restored;
                                    while (pos < group_lcp) {
                                        const int next_bdy = ((pos / PrefixRingCache::BLOCK_TOKENS) + 1) * PrefixRingCache::BLOCK_TOKENS;
                                        const int end_p = std::min(group_lcp, next_bdy);
                                        owner.engine_.advance_slot_prefill_chunk(
                                            parent_slot, pjob->prompt_ids.data(), pos, end_p - pos,
                                            static_cast<int>(pjob->prompt_ids.size()), /*compute_logits=*/false,
                                            pjob->system_prefix_len, pjob->tenant_salt, p_hash);
                                        pos = end_p;
                                    }
                                    ActiveSlot pas;
                                    pas.slot            = parent_slot;
                                    pas.job             = pjob;
                                    pas.prefilling      = true;
                                    pas.prefill_offset  = group_lcp;
                                    pas.restored_tokens = restored;
                                    pas.cur_hash        = p_hash;
                                    pas.t_prefill_start = tp0;
                                    pas.was_batched     = true;
                                    active.push_back(std::move(pas));

                                    for (int k = 1; k < G; ++k) {
                                        const int cs = g_slots[static_cast<size_t>(k)];
                                        auto& cjob = cow_group[static_cast<size_t>(k)];
                                        int forked = owner.engine_.fork_slot_cow(parent_slot, cs);
                                        Hash128 c_hash = p_hash;
                                        if (forked > 0) {
                                            owner.stats_.cow_forks.fetch_add(1, std::memory_order_relaxed);
                                            owner.stats_.cow_shared_tokens.fetch_add(static_cast<uint64_t>(forked), std::memory_order_relaxed);
                                        } else {
                                            c_hash = Hash128{};
                                            forked = owner.engine_.begin_slot_prefill_with_prefix_cache(
                                                cs, cjob->prompt_ids.data(),
                                                static_cast<int>(cjob->prompt_ids.size()),
                                                cjob->system_prefix_len, cjob->tenant_salt, c_hash);
                                        }
                                        ActiveSlot cas;
                                        cas.slot            = cs;
                                        cas.job             = cjob;
                                        cas.prefilling      = true;
                                        cas.prefill_offset  = forked;
                                        cas.restored_tokens = forked;
                                        cas.cur_hash        = c_hash;
                                        cas.t_prefill_start = tp0;
                                        cas.was_batched     = true;
                                        active.push_back(std::move(cas));
                                    }
                                    continue;
                                } catch (const RequestCancelled&) {
                                    for (int k = 0; k < G; ++k) {
                                        owner.engine_.release_slot_pages(g_slots[static_cast<size_t>(k)]);
                                        slot_used[static_cast<size_t>(g_slots[static_cast<size_t>(k)])] = false;
                                    }
                                    finish_job(pjob, true);
                                    std::lock_guard<std::mutex> lk(mtx);
                                    for (int k = G - 1; k >= 1; --k) pending.push_front(std::move(cow_group[static_cast<size_t>(k)]));
                                    continue;
                                } catch (const std::exception& e) {
                                    for (int k = 0; k < G; ++k) {
                                        owner.engine_.release_slot_pages(g_slots[static_cast<size_t>(k)]);
                                        slot_used[static_cast<size_t>(g_slots[static_cast<size_t>(k)])] = false;
                                    }
                                    finish_job(pjob, false, e.what());
                                    std::lock_guard<std::mutex> lk(mtx);
                                    for (int k = G - 1; k >= 1; --k) pending.push_front(std::move(cow_group[static_cast<size_t>(k)]));
                                    continue;
                                }
                            } else {
                                for (int fs : g_slots) slot_used[static_cast<size_t>(fs)] = false;
                                std::lock_guard<std::mutex> lk(mtx);
                                for (int k = G - 1; k >= 0; --k) pending.push_front(std::move(cow_group[static_cast<size_t>(k)]));
                            }
                        }
                    }

                    std::shared_ptr<BatchJob> next_job;
                    bool more_pending = false;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (pending.empty()) break;
                        next_job = std::move(pending.front());
                        pending.pop_front();
                        more_pending = !pending.empty();
                    }
                    if (next_job->cancel.load(std::memory_order_acquire)) {
                        finish_job(next_job, false);
                        continue;
                    }
                    const int s = pick_free_slot();
                    if (s < 0) {
                        std::lock_guard<std::mutex> lk(mtx);
                        pending.push_front(std::move(next_job));
                        break;
                    }
                    slot_used[static_cast<size_t>(s)] = true;
                    try {
                        auto tp0 = std::chrono::steady_clock::now();
                        CancelScope cancel(owner.engine_, [next_job]() {
                            return next_job->cancel.load(std::memory_order_acquire);
                        });
                        next_job->prefix_first_diff = update_prefix_first_diff(
                            owner.last_prompt_tokens_, owner.last_prompt_tenant_salt_, owner.last_prefix_first_diff_,
                            owner.tok_, next_job->prompt_ids, next_job->tenant_salt);
                        if (s == 0 && active.empty() && !more_pending) {
                            // Solo arrival on empty batch: keep full prefill_with_prefix_cache
                            // (supports LazyPHOTON compression + full PrefixRingCache + zero B=1 regression).
                            if (owner.engine_.has_photon() && hf::atomic_tool_schema_enabled() &&
                                next_job->prompt_ids.size() >= 4096) {
                                owner.engine_.set_next_pinned_exact_ranges(
                                    hf::build_atomic_tool_pin_ranges_from_tokens(
                                        next_job->prompt_ids.data(),
                                        static_cast<int>(next_job->prompt_ids.size()),
                                        [&](int64_t id) { return owner.tok_.decode_one(id, false); },
                                        std::max(512, owner.engine_.config().photon_front_exact)));
                            }
                            if (owner.engine_.has_photon() && owner.engine_.config().photon_entropy_gate &&
                                hf::photon_entropy_gate_env_enabled() &&
                                next_job->prompt_ids.size() >= static_cast<size_t>(owner.engine_.config().photon_threshold)) {
                                owner.engine_.set_next_photon_structural_ratios(
                                    hf::photon_classify_structural_from_tokens(
                                        next_job->prompt_ids.data(),
                                        static_cast<int>(next_job->prompt_ids.size()),
                                        [&](int64_t id) { return owner.tok_.decode_one(id, false); }));
                            }
                            int restored = owner.engine_.prefill_with_prefix_cache(
                                next_job->prompt_ids.data(),
                                static_cast<int>(next_job->prompt_ids.size()),
                                /*compute_logits=*/true, /*save_imprints=*/true,
                                /*use_prefix_cache=*/true, next_job->system_prefix_len,
                                next_job->tenant_salt);
                            const int64_t first_id = owner.engine_.sample_token_gpu(next_job->sp, 0);
                            const double prefill_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tp0).count();
                            const bool stop_now = owner.tok_.is_stop_token(first_id) || (1 >= next_job->max_tokens);
                            {
                                std::lock_guard<std::mutex> jlk(next_job->mtx);
                                next_job->restored_tokens = restored;
                                next_job->prefill_ms = prefill_ms;
                                next_job->prefill_done = true;
                                next_job->token_q.push_back(first_id);
                                if (stop_now) next_job->done = true;
                                next_job->cv.notify_all();
                            }
                            if (stop_now) {
                                owner.engine_.release_slot_pages(s);
                                slot_used[static_cast<size_t>(s)] = false;
                            } else {
                                ActiveSlot as;
                                as.slot = s;
                                as.job = std::move(next_job);
                                as.prefilling = false;
                                as.pending_tok = first_id;
                                as.step_ctr = 1;
                                as.emitted = 1;
                                as.was_batched = false;
                                as.spec_bucket = AdaptiveSpecController::context_bucket(as.job->prompt_ids.size());
                                as.spec.init(owner.engine_.has_spec_drafter(), owner.engine_.spec_max_draft_k(),
                                             as.job->sp.temperature, static_cast<int>(as.job->prompt_ids.size()),
                                             as.job->has_explicit_seed, owner.calibrated_m1_ms_[as.spec_bucket]);
                                active.push_back(std::move(as));
                            }
                        } else {
                            // Concurrent arrival: try zero-copy CoW fork from an active slot sharing >= 2048 prefix
                            // first, then fall back to non-blocking PrefixRingCache restore.
                            Hash128 cur_hash{};
                            int restored = 0;
                            if (owner.engine_.cow_paged_kv_enabled() && !active.empty()) {
                                int best_act_idx = -1;
                                int best_lcp = 0;
                                for (size_t ai = 0; ai < active.size(); ++ai) {
                                    const auto& act = active[ai];
                                    if (act.slot == s || act.job->tenant_salt != next_job->tenant_salt) continue;
                                    const int lcp = shared_prefix_len(act.job->prompt_ids, next_job->prompt_ids);
                                    const int act_len = owner.engine_.slot_seq_len(act.slot);
                                    const int eff = std::min(lcp, act_len);
                                    if (eff > best_lcp) {
                                        best_lcp = eff;
                                        best_act_idx = static_cast<int>(ai);
                                    }
                                }
                                if (best_act_idx >= 0) {
                                    auto& act = active[static_cast<size_t>(best_act_idx)];
                                    const int act_len = owner.engine_.slot_seq_len(act.slot);
                                    if (best_lcp == act_len && best_lcp >= CowPagePool::PAGE_SIZE && act.prefilling) {
                                        int fk = owner.engine_.fork_slot_cow(act.slot, s);
                                        if (fk > 0) {
                                            restored = fk;
                                            cur_hash = act.cur_hash;
                                            act.was_batched = true;
                                            owner.stats_.cow_forks.fetch_add(1, std::memory_order_relaxed);
                                            owner.stats_.cow_shared_tokens.fetch_add(static_cast<uint64_t>(fk), std::memory_order_relaxed);
                                        }
                                    } else if (best_lcp >= PrefixRingCache::BLOCK_TOKENS) {
                                        int fk = owner.engine_.fork_slot_cow_from_ring_prefix(
                                            act.slot, s, next_job->prompt_ids.data(), best_lcp,
                                            next_job->system_prefix_len, next_job->tenant_salt, cur_hash);
                                        if (fk > 0) {
                                            restored = fk;
                                            act.was_batched = true;
                                            owner.stats_.cow_forks.fetch_add(1, std::memory_order_relaxed);
                                            owner.stats_.cow_shared_tokens.fetch_add(static_cast<uint64_t>(fk), std::memory_order_relaxed);
                                        }
                                    }
                                }
                            }
                            if (restored == 0) {
                                restored = owner.engine_.begin_slot_prefill_with_prefix_cache(
                                    s, next_job->prompt_ids.data(),
                                    static_cast<int>(next_job->prompt_ids.size()),
                                    next_job->system_prefix_len,
                                    next_job->tenant_salt,
                                    cur_hash);
                            }
                            ActiveSlot as;
                            as.slot = s;
                            as.job = std::move(next_job);
                            as.prefilling = true;
                            as.prefill_offset = restored;
                            as.restored_tokens = restored;
                            as.cur_hash = cur_hash;
                            as.t_prefill_start = tp0;
                            as.was_batched = (s != 0) || owner.engine_.cow_paged_kv_enabled();
                            active.push_back(std::move(as));
                        }
                    } catch (const RequestCancelled&) {
                        owner.engine_.release_slot_pages(s);
                        slot_used[static_cast<size_t>(s)] = false;
                        finish_job(next_job, true);
                    } catch (const std::exception& e) {
                        owner.engine_.release_slot_pages(s);
                        slot_used[static_cast<size_t>(s)] = false;
                        finish_job(next_job, false, e.what());
                    }
                }

                if (active.empty()) break;

                // 2b. Advance ONE bounded prefill chunk on the SRPT prefilling slot
                int decoding_count = 0;
                int prefill_idx = -1;
                int prefill_best_rem = INT_MAX;
                for (size_t i = 0; i < active.size(); ++i) {
                    const auto& a = active[i];
                    if (a.prefilling) {
                        const int rem = static_cast<int>(a.job->prompt_ids.size()) - a.prefill_offset;
                        if (prefill_idx < 0 || (allow_prefill_srpt && rem < prefill_best_rem)) {
                            prefill_idx = static_cast<int>(i);
                            prefill_best_rem = rem;
                        }
                    } else {
                        ++decoding_count;
                    }
                }
                if (prefill_idx >= 0) {
                    const size_t pi = static_cast<size_t>(prefill_idx);
                    auto& a = active[pi];
                    const int M = static_cast<int>(a.job->prompt_ids.size());
                    const int rem = M - a.prefill_offset;
                    const int next_bdy = ((a.prefill_offset / PrefixRingCache::BLOCK_TOKENS) + 1) *
                                         PrefixRingCache::BLOCK_TOKENS;
                    int eff_cap = allow_chunked_prefill
                        ? ((decoding_count > 0 || prefill_chunk_cap_explicit)
                               ? prefill_chunk_cap
                               : PrefixRingCache::BLOCK_TOKENS)
                        : (next_bdy - a.prefill_offset);
                    int take = std::min(rem, eff_cap);
                    if (next_bdy < M && a.prefill_offset + take > next_bdy) {
                        take = next_bdy - a.prefill_offset;
                    }
                    const bool is_last = (a.prefill_offset + take >= M);
                    try {
                        CancelScope cancel(owner.engine_, [job = a.job]() {
                            return job->cancel.load(std::memory_order_acquire);
                        });
                        owner.engine_.advance_slot_prefill_chunk(
                            a.slot, a.job->prompt_ids.data(), a.prefill_offset, take, M,
                            /*compute_logits=*/true, a.job->system_prefix_len,
                            a.job->tenant_salt, a.cur_hash);
                        a.prefill_offset += take;
                        if (is_last) {
                            const int64_t first_id = owner.engine_.sample_token_gpu(a.job->sp, 0);
                            const double prefill_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - a.t_prefill_start).count();
                            const bool stop_now = owner.tok_.is_stop_token(first_id) || (1 >= a.job->max_tokens);
                            {
                                std::lock_guard<std::mutex> jlk(a.job->mtx);
                                a.job->restored_tokens = a.restored_tokens;
                                a.job->prefill_ms = prefill_ms;
                                a.job->prefill_done = true;
                                a.job->token_q.push_back(first_id);
                                if (stop_now) a.job->done = true;
                                a.job->cv.notify_all();
                            }
                            if (stop_now) {
                                owner.engine_.release_slot_pages(a.slot);
                                slot_used[static_cast<size_t>(a.slot)] = false;
                                active.erase(active.begin() + static_cast<std::ptrdiff_t>(pi));
                            } else {
                                a.prefilling = false;
                                a.pending_tok = first_id;
                                a.step_ctr = 1;
                                a.emitted = 1;
                                a.spec_bucket = AdaptiveSpecController::context_bucket(a.job->prompt_ids.size());
                                a.spec.init(owner.engine_.has_spec_drafter(), owner.engine_.spec_max_draft_k(),
                                            a.job->sp.temperature, M,
                                            a.job->has_explicit_seed, owner.calibrated_m1_ms_[a.spec_bucket]);
                            }
                        }
                    } catch (const RequestCancelled&) {
                        evict_idx(pi, true);
                    } catch (const std::exception& e) {
                        evict_idx(pi, false, e.what());
                    }
                }

                if (active.empty()) break;

                // 3. Adaptive decode burst over ready (!prefilling) slots!
                bool any_prefill_rem = false;
                int min_prefill_rem = INT_MAX;
                for (const auto& a : active) {
                    if (!a.prefilling) continue;
                    any_prefill_rem = true;
                    const int rem = static_cast<int>(a.job->prompt_ids.size()) - a.prefill_offset;
                    if (rem < min_prefill_rem) min_prefill_rem = rem;
                }
                const bool long_prefill_pending = any_prefill_rem && (min_prefill_rem > 2048);

                std::vector<size_t> dec_idx;
                dec_idx.reserve(active.size());
                for (size_t i = 0; i < active.size(); ++i) {
                    if (!active[i].prefilling) dec_idx.push_back(i);
                }
                if (dec_idx.empty()) continue;

                const bool solo_cow_ok = (!owner.engine_.cow_paged_kv_enabled()) ||
                                         (active.size() == 1 && owner.engine_.can_solo_spec_slot0());
                if (dec_idx.size() == 1 && active[dec_idx[0]].slot == 0 && !active[dec_idx[0]].was_batched && solo_cow_ok) {
                    // Single-stream speculative decode (DFlash-2/DFly2/MTP) on slot 0 — even while
                    // companion slots are chunk-prefilling on slots 1..N-1!
                    const int burst = long_prefill_pending ? spec_burst_cap : 1;
                    const size_t ai = dec_idx[0];
                    for (int step_i = 0; step_i < burst; ++step_i) {
                        if (step_i > 0 && (has_pending_jobs() || owner.exclusive_waiters_.load(std::memory_order_acquire) > 0)) {
                            break;
                        }
                        auto& a = active[ai];
                        if (a.job->cancel.load(std::memory_order_acquire)) {
                            evict_idx(ai, false);
                            break;
                        }
                        if (owner.engine_.seq_len() + 1 > slot_cap) {
                            evict_idx(ai);
                            break;
                        }
                        try {
                            auto ts0 = std::chrono::steady_clock::now();
                            const int spec_room = owner.engine_.speculative_room(slot_cap, a.pending_tok);
                            const bool can_spec = (a.spec.use_spec || owner.engine_.has_ngram_lookup_match(a.pending_tok)) && (spec_room >= 1);
                            bool finished = false;
                            if (can_spec) {
                                const int k_req = std::min(a.spec.cur_k, spec_room);
                                auto r = owner.engine_.decode_step_speculative(a.pending_tok, k_req, a.job->sp, a.step_ctr++);
                                double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                                const bool had_oh = owner.engine_.consume_step_overhead();
                                {
                                    std::lock_guard<std::mutex> jlk(a.job->mtx);
                                    for (int j = 0; j < r.num_emitted && !finished; ++j) {
                                        const int64_t tid = r.emitted_tokens[j];
                                        a.job->token_q.push_back(tid);
                                        ++a.emitted;
                                        if (owner.tok_.is_stop_token(tid) || a.emitted >= a.job->max_tokens) {
                                            finished = true;
                                        }
                                    }
                                    a.job->cv.notify_all();
                                }
                                a.pending_tok = r.emitted_tokens[r.num_emitted - 1];
                                if (r.skipped_to_m1) a.spec.observe_m1(step_ms, had_oh);
                                else                 a.spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                            } else {
                                owner.engine_.forward_tokens(&a.pending_tok, 1, true);
                                a.pending_tok = owner.engine_.sample_token_gpu(a.job->sp, a.step_ctr++);
                                double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                                const bool had_oh = owner.engine_.consume_step_overhead();
                                {
                                    std::lock_guard<std::mutex> jlk(a.job->mtx);
                                    a.job->token_q.push_back(a.pending_tok);
                                    ++a.emitted;
                                    if (owner.tok_.is_stop_token(a.pending_tok) || a.emitted >= a.job->max_tokens) {
                                        finished = true;
                                    }
                                    a.job->cv.notify_all();
                                }
                                a.spec.observe_m1(step_ms, had_oh);
                            }
                            if (finished) {
                                evict_idx(ai);
                                break;
                            }
                        } catch (const std::exception& e) {
                            evict_idx(ai, false, e.what());
                            break;
                        }
                    }
                } else {
                    // Continuous-batching multi-slot decode burst (B = 1..max_slots, single HIP Graph launch!)
                    const int burst = long_prefill_pending ? decode_burst_cap : 1;
                    for (int step_i = 0; step_i < burst; ++step_i) {
                        if (step_i > 0 && (has_pending_jobs() || owner.exclusive_waiters_.load(std::memory_order_acquire) > 0)) {
                            break;
                        }
                        std::vector<size_t> cur_dec;
                        cur_dec.reserve(active.size());
                        for (size_t i = 0; i < active.size(); ++i) {
                            if (!active[i].prefilling) cur_dec.push_back(i);
                        }
                        const int B = static_cast<int>(cur_dec.size());
                        if (B == 0) break;

                        int32_t sids[HyperFoldEngine::MAX_BATCH_SLOTS];
                        int64_t cur_toks[HyperFoldEngine::MAX_BATCH_SLOTS];
                        SamplingParams sps[HyperFoldEngine::MAX_BATCH_SLOTS];
                        uint64_t ctrs[HyperFoldEngine::MAX_BATCH_SLOTS];
                        int64_t nxt_toks[HyperFoldEngine::MAX_BATCH_SLOTS];

                        for (int m = 0; m < B; ++m) {
                            auto& a = active[cur_dec[static_cast<size_t>(m)]];
                            a.was_batched = true;
                            sids[m]     = a.slot;
                            cur_toks[m] = a.pending_tok;
                            sps[m]      = a.job->sp;
                            ctrs[m]     = a.step_ctr++;
                        }
                        try {
                            owner.engine_.forward_batch_decode(sids, cur_toks, sps, ctrs, B, nxt_toks);
                            std::vector<size_t> to_evict;
                            for (int m = 0; m < B; ++m) {
                                const size_t ai = cur_dec[static_cast<size_t>(m)];
                                auto& a = active[ai];
                                const int64_t tid = nxt_toks[m];
                                a.pending_tok = tid;
                                ++a.emitted;
                                const bool finished = owner.tok_.is_stop_token(tid) ||
                                                      a.emitted >= a.job->max_tokens ||
                                                      owner.engine_.slot_seq_len(a.slot) + 1 >= slot_cap;
                                {
                                    std::lock_guard<std::mutex> jlk(a.job->mtx);
                                    ++a.job->batch_steps;
                                    a.job->token_q.push_back(tid);
                                    a.job->cv.notify_all();
                                }
                                if (finished) to_evict.push_back(ai);
                            }
                            for (size_t k = to_evict.size(); k-- > 0;) {
                                evict_idx(to_evict[k]);
                            }
                        } catch (const std::exception& e) {
                            for (size_t k = cur_dec.size(); k-- > 0;) {
                                evict_idx(cur_dec[k], false, e.what());
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
};

OpenAiHttpServer::~OpenAiHttpServer() {
    if (scheduler_) scheduler_->stop_and_join();
    engine_.stop_prefetch_async();
}

void OpenAiHttpServer::run() {
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN);
#if defined(SIGHUP)
    std::signal(SIGHUP, [](int) {
        g_lsa_acl_reload_requested.store(true, std::memory_order_release);
    });
#endif
#endif
    httplib::Server svr;
    svr_ptr_ = &svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_timeout(30);
    svr.set_payload_max_length(64ULL << 20); // 64 MiB JSON body for 400K..2M prompts

    // CacheScout installs host-RAM ring slots only while inference is idle; disk I/O runs unlocked.
    engine_.set_prefetch_install_gate([this](const std::function<void()>& fn) {
        std::lock_guard<std::mutex> lk(gen_mtx_);
        fn();
    });
    struct PrefetchStopGuard {
        HyperFoldEngine& e;
        ~PrefetchStopGuard() { e.stop_prefetch_async(); }
    } prefetch_stop_guard{engine_};

    if (engine_.max_batch_slots() > 1) {
        scheduler_ = std::make_unique<BatchScheduler>(*this);
        scheduler_->start();
    }
    struct SchedStopGuard {
        std::unique_ptr<BatchScheduler>& s;
        ~SchedStopGuard() { if (s) { s->stop_and_join(); s.reset(); } }
    } sched_stop_guard{scheduler_};

    struct ExclusiveGuard {
        std::atomic<int>& waiters;
        BatchScheduler* sched;
        std::unique_lock<std::mutex> lk;
        ExclusiveGuard(std::atomic<int>& w, std::mutex& m, BatchScheduler* sc) : waiters(w), sched(sc) {
            waiters.fetch_add(1, std::memory_order_acq_rel);
            lk = std::unique_lock<std::mutex>(m);
            waiters.fetch_sub(1, std::memory_order_acq_rel);
        }
        ~ExclusiveGuard() {
            if (lk.owns_lock()) lk.unlock();
            if (sched) sched->wake();
        }
    };

    const auto effective_max_ctx = [&]() -> int {
        int cap = engine_.total_context_capacity();
        if (cfg_.max_context_override > 0) cap = std::min(cap, cfg_.max_context_override);
        return std::max(1, cap);
    };

    auto serve_web_ui = [](const httplib::Request&, httplib::Response& res) {
        const auto html = web_ui_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr.Get("/", serve_web_ui);
    svr.Get("/ui", serve_web_ui);
    web_tools::register_web_tool_routes(svr, cfg_.web_fetch_enabled, cfg_.web_search_enabled, cfg_.ext_tools_path);

    svr.Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const char* drafter = engine_.has_dflash2() ? "dflash2"
                            : (engine_.has_dfly2() ? "dfly2"
                            : (engine_.has_mtp() ? "mtp"
                            : (cfg_.ngram_draft ? "ngram" : "none")));
        const auto& s = stats_;
        nlohmann::json j = {
            {"engine", "qwen4"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"kv_cache", engine_.kv_cache_mode_name()},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"cow_paged_kv", {
                {"enabled", engine_.cow_paged_kv_enabled()},
                {"used_pages", engine_.cow_used_pages()},
                {"shared_pages", engine_.cow_shared_pages()},
                {"free_pages", engine_.cow_free_pages()},
                {"forks_total", s.cow_forks.load(std::memory_order_relaxed)},
                {"shared_tokens_total", s.cow_shared_tokens.load(std::memory_order_relaxed)}
            }},
            {"moe_verify_fanout", [&]() {
                const auto f = get_moe_verify_fanout_stats();
                nlohmann::json by_m = nlohmann::json::object();
                for (int m = 1; m <= MoeVerifyFanoutStats::MAX_M; ++m) {
                    if (f.calls[m] > 0) {
                        by_m[std::to_string(m)] = {
                            {"calls", f.calls[m]},
                            {"mean_unique_experts", std::round(100.0 * double(f.unique_experts_sum[m]) / double(f.calls[m])) / 100.0}
                        };
                    }
                }
                return nlohmann::json{
                    {"enabled", f.enabled},
                    {"total_calls", f.total_calls},
                    {"mean_unique_experts", f.total_calls > 0
                        ? (std::round(100.0 * double(f.total_unique_experts) / double(f.total_calls)) / 100.0)
                        : 0.0},
                    {"by_width", std::move(by_m)}
                };
            }()},
            {"drafter", drafter},
            {"photon_enabled", engine_.has_photon()},
            {"lora_enabled", engine_.has_lora()},
            {"lora_rank", engine_.lora_rank()},
            {"lora_vram_mib", std::round(engine_.vram_lora_mib() * 100.0) / 100.0},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", busy_.load()},
            {"last_prefix_first_diff", last_prefix_first_diff_.load(std::memory_order_relaxed)},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"tpot_p50_ms", std::round(telemetry_.tpot_p50_ms() * 1000.0) / 1000.0},
            {"tpot_p99_ms", std::round(telemetry_.tpot_p99_ms() * 1000.0) / 1000.0},
            {"tpot_samples", telemetry_.tpot_sample_count()},
            {"graph_hit_rate", std::round(engine_.graph_hit_rate() * 10000.0) / 10000.0},
            {"graph_hits", engine_.graph_hits()},
            {"graph_misses", engine_.graph_misses()},
            {"vram", {
                {"used_mib", std::round((tot_b - free_b) / 104857.6) / 10.0},
                {"total_mib", std::round(tot_b / 104857.6) / 10.0},
                {"arena_mib", std::round(engine_.vram_total_mib() * 10.0) / 10.0},
                {"weights_mib", std::round(engine_.vram_weights_mib() * 10.0) / 10.0}
            }},
            {"context", {
                {"seq_len", engine_.seq_len()},
                {"max_context", effective_max_ctx()}
            }},
            {"prefix_ring", {
                {"enabled", engine_.prefix_ring().enabled()},
                {"gdn_state_int8", engine_.prefix_ring().gdn_state_int8()},
                {"state_gdn_bytes", engine_.prefix_ring().state_gdn_bytes()},
                {"state_slot_bytes", engine_.prefix_ring().state_slot_bytes()},
                {"kv_live", engine_.prefix_ring().live_kv_slots()},
                {"kv_slots", engine_.prefix_ring().num_kv_slots()},
                {"state_live", engine_.prefix_ring().live_state_slots()},
                {"state_slots", engine_.prefix_ring().num_state_slots()},
                {"spill_enabled", engine_.prefix_ring().disk_spill().enabled()},
                {"cache_scout_enabled", cache_scout_env_enabled()},
                {"prefetch_warmed_chunks", engine_.prefix_ring().prefetch_warmed_chunks()},
                {"dram_hits", engine_.prefix_ring().dram_chunk_hits()},
                {"l3_hits", engine_.prefix_ring().disk_spill().l3_kv_hits()},
                {"l3_spills", engine_.prefix_ring().disk_spill().l3_spills()},
                {"spill_compact_enabled", engine_.prefix_ring().spill_compact_config().active()},
                {"spill_compact_ratio", engine_.prefix_ring().spill_compact_config().ratio},
                {"spill_compact_chunks", engine_.prefix_ring().spill_compact_chunks()},
                {"spill_compact_raw_mib", std::round(engine_.prefix_ring().spill_compact_raw_bytes() / 104857.6) / 10.0},
                {"spill_compact_disk_mib", std::round(engine_.prefix_ring().spill_compact_disk_bytes() / 104857.6) / 10.0},
                {"last_restore_compacted_chunks", engine_.prefix_ring().last_restore_compacted_chunks()},
                {"spill_mib", std::round(engine_.prefix_ring().disk_spill().total_bytes() / 104857.6) / 10.0},
                {"last_restore_ms", engine_.prefix_ring().last_restore_ms()},
                {"last_restore_copied_chunks", engine_.prefix_ring().last_restore_copied_chunks()},
                {"last_restore_skipped_chunks", engine_.prefix_ring().last_restore_skipped_chunks()},
                {"total_restores", engine_.prefix_ring().total_restores()},
                {"total_restore_ms", engine_.prefix_ring().total_restore_ms()},
                {"kv_chunk_bytes", engine_.prefix_ring().kv_chunk_bytes()},
                {"tail_slots", engine_.prefix_ring().tail_slots()},
                {"tail_captures", engine_.prefix_ring().tail_captures()},
                {"tail_hits", engine_.prefix_ring().tail_hits()},
                {"last_tail_restore_ms", engine_.prefix_ring().last_tail_restore_ms()}
            }},
            {"totals", {
                {"requests", req_count_.load()},
                {"completed", s.completed.load()},
                {"errors", err_count_.load()},
                {"cancelled", s.cancelled.load()},
                {"prompt_tokens", s.prompt_tokens.load()},
                {"prefix_hit_tokens", s.prefix_hit_tokens_total.load()},
                {"prefix_prompt_tokens_total", s.prefix_prompt_tokens_total.load()},
                {"prefix_hit_tokens_total", s.prefix_hit_tokens_total.load()},
                {"prefix_full_hits", s.prefix_full_hits.load()},
                {"prefix_cold", s.prefix_cold.load()},
                {"prefix_mismatch_early", s.prefix_mismatch_early.load()},
                {"prefix_mismatch_late", s.prefix_mismatch_late.load()},
                {"prefix_hit_ratio", s.ratio()},
                {"output_tokens", s.output_tokens.load()},
                {"reasoning_tokens", s.reasoning_tokens.load()},
                {"prefill_s", s.prefill_us.load() / 1e6},
                {"decode_s", s.decode_us.load() / 1e6},
                {"decode_tokens", s.decode_tokens.load()},
                {"spec_steps", s.spec_steps.load()},
                {"spec_accepted", s.spec_accepted.load()}
            }},
            {"active", telemetry_.active_json()},
            {"recent", telemetry_.recent_json()},
            {"history_buckets", telemetry_.history_buckets_json()},
            {"medians", telemetry_.medians_json()},
            {"context_buckets", telemetry_.context_buckets_json()}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        nlohmann::json j = {
            {"status", "ok"},
            {"engine", "hyperfold-3090"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            // What this server can do beyond plain prefill and decode; clients may key off it.
            {"features", [&] {
                nlohmann::json f = nlohmann::json::array({"prefix_ring_capture", "cancel",
                                                          cfg_.ngram_draft ? "ngram_draft" : "no_ngram_draft",
                                                          "pin_system_prefix", "think_budget"});
                if (engine_.session_resume_enabled()) {
                    f.push_back("session_resume");
                    f.push_back("guest");
                }
                const char* dsa_e = std::getenv("HF_PHOTON_DSA");
                if (engine_.has_photon() && dsa_e && std::atoi(dsa_e) != 0) {
                    f.push_back("photon_dsa_v2");
                }
                if (vision_ && vision_->loaded()) {
                    f.push_back("vision_tower");
                }
                if (lsa_memory_) {
                    f.push_back("lsa_memory_v1");
                }
                if (lsa_auth_.enabled()) {
                    f.push_back("kvgov_boundary_salting");
                    f.push_back("lsa_acl_hot_reload");
                }
                if (engine_.moe_cache_enabled()) {
                    f.push_back("in_graph_moe_cache");
                }
                if (cache_scout_env_enabled()) {
                    f.push_back("cache_scout");
                }
                return f;
            }()},
            {"lsa_memory_enabled", static_cast<bool>(lsa_memory_)},
            {"lsa_auth_enabled", lsa_auth_.enabled()},
            {"lsa_auth_principals", lsa_auth_.num_principals()},
            {"lsa_auth_generation", lsa_auth_.generation()},
            {"vision_enabled", vision_ && vision_->loaded()},
            {"vision_max_attachments", cfg_.vision_max_attachments},
            {"vision_max_pixels", cfg_.vision_max_pixels},
            {"vision_min_pixels", cfg_.vision_min_pixels},
            {"vision_video_side", cfg_.vision_video_side},
            {"vision_video_fps", cfg_.vision_video_fps},
            {"vision_allow_http", cfg_.vision_allow_http},
            {"vision_allow_local_files", cfg_.vision_allow_local_files},
            {"think_budget", cfg_.think_budget},
            {"model_id", cfg_.model_id},
            {"busy", busy_.load()},
            {"requests", req_count_.load()},
            {"errors", err_count_.load()},
            {"vram_arena_mib", engine_.vram_total_mib()},
            {"vram_weights_mib", engine_.vram_weights_mib()},
            {"vram_used_gib", std::round((tot_b - free_b) / 10737418.24) / 100.0},
            {"vram_total_gib", std::round(tot_b / 10737418.24) / 100.0},
            {"max_context_tokens", engine_.max_context_tokens()},
            {"effective_max_context", effective_max_ctx()},
            {"seq_len", engine_.seq_len()},
            {"dfly2_enabled", engine_.has_dfly2()},
            {"dfly2_vram_mib", engine_.vram_dfly2_mib()},
            {"dflash2_enabled", engine_.has_dflash2()},
            {"dflash2_vram_mib", engine_.vram_dflash2_mib()},
            {"mtp_enabled", engine_.has_mtp()},
            {"photon_enabled", engine_.has_photon()},
            {"lora_enabled", engine_.has_lora()},
            {"lora_rank", engine_.lora_rank()},
            {"lora_vram_mib", std::round(engine_.vram_lora_mib() * 100.0) / 100.0},
            {"photon_dsa_enabled", engine_.has_photon() && std::getenv("HF_PHOTON_DSA") != nullptr && std::atoi(std::getenv("HF_PHOTON_DSA")) != 0},
            {"photon_threshold", cfg_.photon_threshold},
            {"photon_vram_mib", engine_.vram_photon_mib()},
            {"prefill_chunk", std::getenv("HF_PREFILL_CHUNK") ? std::atoi(std::getenv("HF_PREFILL_CHUNK")) : 1024},
            {"exl3_cublas_mode", std::getenv("HF_EXL3_CUBLAS") ? std::atoi(std::getenv("HF_EXL3_CUBLAS")) : 0},
            {"photon_comp_bias", [&]() -> double {
                const char* cb = std::getenv("HF_PHOTON_COMP_BIAS");
                if (cb) return std::atof(cb);
                const char* dsa = std::getenv("HF_PHOTON_DSA");
                return (dsa && std::atoi(dsa) != 0) ? 2.25 : 0.0;
            }()},
            {"tier2_kv_enabled", engine_.has_tier2_kv()},
            {"total_context_capacity", engine_.total_context_capacity()},
            {"default_max_tokens", cfg_.default_max_tokens},
            {"prefix_ring_enabled", engine_.prefix_ring().enabled()},
            {"prefix_ring_kv_slots", engine_.prefix_ring().num_kv_slots()},
            {"prefix_ring_state_slots", engine_.prefix_ring().num_state_slots()},
            {"prefix_ring_kv_live", engine_.prefix_ring().live_kv_slots()},
            {"prefix_ring_state_live", engine_.prefix_ring().live_state_slots()},
            {"prefix_ring_kv_pinned", engine_.prefix_ring().pinned_kv_slots()},
            {"prefix_ring_state_pinned", engine_.prefix_ring().pinned_state_slots()},
            {"prefix_spill_enabled", engine_.prefix_ring().disk_spill().enabled()},
            {"prefix_spill_kv_entries", engine_.prefix_ring().disk_spill().num_kv_entries()},
            {"prefix_spill_state_entries", engine_.prefix_ring().disk_spill().num_state_entries()},
            {"prefix_spill_bytes", engine_.prefix_ring().disk_spill().total_bytes()},
            {"prefix_l3_kv_hits", engine_.prefix_ring().disk_spill().l3_kv_hits()},
            {"prefix_l3_state_hits", engine_.prefix_ring().disk_spill().l3_state_hits()},
            {"prefix_l3_spills", engine_.prefix_ring().disk_spill().l3_spills()},
            {"prefix_spill_compact_enabled", engine_.prefix_ring().spill_compact_config().active()},
            {"prefix_spill_compact_chunks", engine_.prefix_ring().spill_compact_chunks()},
            {"prefix_spill_compact_raw_bytes", engine_.prefix_ring().spill_compact_raw_bytes()},
            {"prefix_spill_compact_disk_bytes", engine_.prefix_ring().spill_compact_disk_bytes()},
            {"prefix_ring_dram_hits", engine_.prefix_ring().dram_chunk_hits()}
        };
        append_moe_cache_health_json(j, snapshot_moe_cache_health());
        res.set_content(j.dump(), "application/json");
    });

    // Prometheus text exposition. Counters are cumulative, so rates (decode tok/s, prefill tok/s,
    // draft acceptance) come from deltas between scrapes.
    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        std::string o;
        char buf[512];
        auto metric = [&](const char* type, const char* name, const char* help, double v) {
            std::snprintf(buf, sizeof buf, "# HELP nefon_%s %s\n# TYPE nefon_%s %s\nnefon_%s %.17g\n",
                          name, help, name, type, name, v);
            o += buf;
        };
        const auto& s = stats_;
        metric("counter", "requests_total", "Requests accepted for generation.", double(req_count_.load()));
        metric("counter", "requests_completed_total", "Requests that ran to completion.", double(s.completed.load()));
        metric("counter", "errors_total", "Rejected or failed requests.", double(err_count_.load()));
        metric("counter", "requests_cancelled_total", "Requests cancelled by a client disconnect mid-run.", double(s.cancelled.load()));
        metric("counter", "requests_zero_output_total", "Completed requests with no output token (client left during prefill).", double(s.zero_output.load()));
        metric("counter", "prompt_tokens_total", "Prompt tokens received.", double(s.prompt_tokens.load()));
        metric("counter", "prefix_prompt_tokens_total", "Prompt tokens evaluated for prefix-cache hit classification.", double(s.prefix_prompt_tokens_total.load()));
        metric("counter", "prefix_hit_tokens_total", "Prompt tokens restored from a cache instead of prefilled.", double(s.prefix_hit_tokens_total.load()));
        metric("counter", "prefix_full_hits_total", "Requests whose restored prefix was a full hit (>=95% or within 16 tokens).", double(s.prefix_full_hits.load()));
        metric("counter", "prefix_cold_total", "Requests with a cold prefix cache (0..63 hit tokens).", double(s.prefix_cold.load()));
        metric("counter", "prefix_mismatch_early_total", "Requests with an early prefix mismatch (<25% hit).", double(s.prefix_mismatch_early.load()));
        metric("counter", "prefix_mismatch_late_total", "Requests with a late prefix mismatch (25%..<95% hit).", double(s.prefix_mismatch_late.load()));
        metric("gauge", "prefix_hit_ratio", "Aggregate restored prompt-token ratio across completed requests.", s.ratio());
        const uint64_t out_toks = s.output_tokens.load();
        const uint64_t reas_toks = s.reasoning_tokens.load();
        metric("counter", "output_tokens_total", "Tokens generated.", double(out_toks));
        metric("counter", "reasoning_tokens_total", "Generated tokens inside the <think> block.", double(reas_toks));
        metric("counter", "content_tokens_total", "Generated tokens outside <think> (answer text and tool calls).",
               double(out_toks >= reas_toks ? out_toks - reas_toks : 0));
        metric("counter", "prefill_seconds_total", "Time from request start to the first token.", s.prefill_us.load() / 1e6);
        metric("counter", "decode_seconds_total", "Decode time after the first token.", s.decode_us.load() / 1e6);
        metric("counter", "decode_tokens_total", "Tokens produced in decode_seconds_total.", double(s.decode_tokens.load()));
        metric("counter", "spec_steps_total", "Speculative decode steps.", double(s.spec_steps.load()));
        metric("counter", "spec_accepted_tokens_total", "Draft tokens accepted over all speculative steps.", double(s.spec_accepted.load()));
        metric("counter", "m1_steps_total", "Plain single-token decode steps.", double(s.m1_steps.load()));
        metric("counter", "think_budget_forced_total", "Requests whose reasoning was cut by the thinking budget.", double(s.think_forced.load()));
        o += "# HELP nefon_finish_total Completed requests by finish reason (OpenAI finish_reason / Anthropic stop_reason).\n"
             "# TYPE nefon_finish_total counter\n";
        {
            std::lock_guard<std::mutex> lk(finish_mtx_);
            for (const auto& [reason, n] : finish_) {
                std::snprintf(buf, sizeof buf, "nefon_finish_total{reason=\"%s\"} %llu\n", reason.c_str(),
                              static_cast<unsigned long long>(n));
                o += buf;
            }
        }
        metric("gauge", "busy", "1 while a request is generating.", busy_.load() ? 1 : 0);
        metric("gauge", "seq_len", "Tokens in the engine's live sequence.", double(engine_.seq_len()));
        metric("gauge", "effective_max_context_tokens", "Context limit in effect.", double(effective_max_ctx()));
        metric("gauge", "tpot_p50_ms", "Median inter-token decode latency (ms) over recent decode tokens.", telemetry_.tpot_p50_ms());
        metric("gauge", "tpot_p99_ms", "99th-percentile inter-token decode latency (ms) over recent decode tokens.", telemetry_.tpot_p99_ms());
        metric("gauge", "tpot_samples", "Number of inter-token latency samples in the TPOT ring buffer.", double(telemetry_.tpot_sample_count()));
        metric("gauge", "graph_hit_rate", "Fraction of decode/verify/draft steps executing a cached CUDA/HIP graph.", engine_.graph_hit_rate());
        metric("counter", "graph_hits_total", "Decode/verify/draft steps executed via a cached CUDA/HIP graph.", double(engine_.graph_hits()));
        metric("counter", "graph_misses_total", "Decode/verify/draft steps that required cold graph capture or eager fallback.", double(engine_.graph_misses()));
        metric("gauge", "device_memory_used_bytes", "Device memory in use.", double(tot_b - free_b));
        metric("gauge", "device_memory_total_bytes", "Device memory total.", double(tot_b));
        {
            const MoeCacheHealthInfo mci = snapshot_moe_cache_health();
            metric("gauge", "moe_cache_enabled", "1 when In-Graph MoE Cache is active.", mci.enabled ? 1.0 : 0.0);
            metric("gauge", "moe_cache_zero_copy", "1 when MoE host slab is zero-copy GPU mapped.", mci.zero_copy ? 1.0 : 0.0);
            metric("gauge", "moe_cache_slots", "Total VRAM expert slots in In-Graph MoE Cache.", double(mci.slots));
            metric("gauge", "moe_cache_vram_mib", "VRAM bank size (MiB) of In-Graph MoE Cache.", mci.vram_mib);
            metric("counter", "moe_cache_hits_total", "Cumulative MoE cache hits.", double(mci.total_hits));
            metric("counter", "moe_cache_misses_total", "Cumulative MoE cache misses.", double(mci.total_misses));
            metric("counter", "moe_cache_fill_bytes_total", "Cumulative bytes streamed over PCIe into MoE cache.", double(mci.total_fill_bytes));
            metric("gauge", "moe_cache_hit_rate", "Cumulative MoE cache hit rate [0..1].", mci.hit_rate());
            metric("gauge", "moe_cache_h2d_mib_per_tok", "Average PCIe H2D fill MiB per processed token.", mci.h2d_mib_per_tok());
        }
        res.set_content(o, "text/plain; version=0.0.4");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = make_models_response(
            cfg_.model_id,
            engine_.total_context_capacity(),
            cfg_.max_context_override,
            static_cast<int64_t>(std::time(nullptr)));
        res.set_content(j.dump(), "application/json");
    });
    http_common::register_model_detail_endpoint(svr, cfg_.model_id, effective_max_ctx(), "nefon");
    http_common::register_tokenize_endpoints(svr, tok_);
    static std::atomic<uint64_t> q4_qdepth{0};
    static http_common::LogRingBuffer q4_log_ring{128};
    http_common::register_queue_and_logs_endpoints(
        svr, q4_qdepth, q4_log_ring, [this]() { return busy_.load(); });

    // CacheScout async NVMe->RAM prefix warm-up. Returns immediately; disk I/O runs on the
    // engine's background worker and never holds inference locks. NEFON_CACHE_SCOUT=0 opts out.
    svr.Post("/v1/cache/prefetch", [&](const httplib::Request& req, httplib::Response& res) {
        const auto disabled = [&]() {
            res.status = 200;
            res.set_content(nlohmann::json{{"ok", true}, {"enabled", false}}.dump(), "application/json");
        };
        if (!cache_scout_env_enabled()) {
            disabled();
            return;
        }
        Hash128 req_tenant_salt{};
        if (lsa_auth_.enabled()) {
            const auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (pol) {
                req_tenant_salt = pol->tenant_salt;
            } else if (cfg_.memory_acl_strict_chat) {
                ++err_count_;
                res.status = 401;
                res.set_content(nlohmann::json{{"error", {{"message", "Unauthorized: valid Bearer token required"}}}}.dump(), "application/json");
                return;
            } else {
                req_tenant_salt = lsa_auth_.unauth_salt();
            }
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception&) {
            disabled();
            return;
        }
        if (!body.is_object() || !body.contains("messages") || !body["messages"].is_array() ||
            body["messages"].empty() || count_visual_blocks(body["messages"]) > 0) {
            disabled();
            return;
        }
        try {
            nlohmann::json tools = (body.contains("tools") && body["tools"].is_array())
                ? body["tools"] : nlohmann::json::array();
            ChatEncodeOptions copts;
            copts.add_generation_prompt = true;
            const nlohmann::json* ctk = (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
                ? &body["chat_template_kwargs"] : nullptr;
            if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
                copts.enable_thinking = body["enable_thinking"].get<bool>();
            } else if (ctk && ctk->contains("enable_thinking") && (*ctk)["enable_thinking"].is_boolean()) {
                copts.enable_thinking = (*ctk)["enable_thinking"].get<bool>();
            }
            if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
                copts.reasoning_effort = body["reasoning_effort"].get<std::string>();
            } else if (ctk && ctk->contains("reasoning_effort") && (*ctk)["reasoning_effort"].is_string()) {
                copts.reasoning_effort = (*ctk)["reasoning_effort"].get<std::string>();
            }
            if (body.contains("preserve_thinking") && body["preserve_thinking"].is_boolean()) {
                copts.preserve_thinking = body["preserve_thinking"].get<bool>();
            } else if (ctk && ctk->contains("preserve_thinking") && (*ctk)["preserve_thinking"].is_boolean()) {
                copts.preserve_thinking = (*ctk)["preserve_thinking"].get<bool>();
            }
            const std::vector<int64_t> pids = chat_.render_tokens(body["messages"], tools, copts);
            const int pinned_prefix = static_cast<int>(chat_.system_prefix_len(pids.data(), pids.size()));
            const size_t queued_tokens = pids.empty()
                ? 0
                : engine_.prefetch_prefix_async(pids, pinned_prefix, req_tenant_salt);
            if (queued_tokens == 0) {
                disabled();
                return;
            }
            res.status = 202;
            res.set_content(nlohmann::json{{"ok", true}, {"queued_tokens", queued_tokens}, {"enabled", true}}.dump(),
                            "application/json");
        } catch (const std::exception&) {
            disabled();
        }
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        Hash128 req_tenant_salt{};
        if (lsa_auth_.enabled()) {
            const auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (pol) {
                req_tenant_salt = pol->tenant_salt;
            } else if (cfg_.memory_acl_strict_chat) {
                ++err_count_;
                res.status = 401;
                res.set_content(nlohmann::json{{"error", {{"message", "Unauthorized: valid Bearer token required"}}}}.dump(), "application/json");
                return;
            } else {
                // Localhost non-strict chat fallback: isolate unauthenticated callers into
                // their own KVGov salt so they can never collide with any authenticated tenant!
                req_tenant_salt = lsa_auth_.unauth_salt();
            }
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "messages array required"}}}}.dump(), "application/json");
            return;
        }

        const bool stream = (body.contains("stream") && body["stream"].is_boolean()) ? body["stream"].get<bool>() : false;
        const float temperature = json_float_or(body, "temperature", 0.6f);
        const float top_p = json_float_or(body, "top_p", 0.95f);
        const int top_k = json_int_or(body, "top_k", 64);
        int max_tokens = cfg_.default_max_tokens;
        if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            max_tokens = body["max_tokens"].get<int>();
        } else if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
            max_tokens = body["max_completion_tokens"].get<int>();
        }
        max_tokens = std::clamp(max_tokens, 1, cfg_.cap_max_tokens);
        int client_think = client_think_budget(body);
        const bool has_explicit_seed = body.contains("seed") && body["seed"].is_number_integer();
        uint64_t seed = has_explicit_seed
            ? static_cast<uint64_t>(body["seed"].get<int64_t>())
            : static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());

        std::vector<std::string> stops;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto& s : body["stop"]) if (s.is_string()) stops.push_back(s.get<std::string>());
            }
        }

        LogprobRequest lp_req;
        try {
            lp_req = parse_openai_logprobs_request(body, /*is_completions_api=*/false);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        ChatEncodeOptions copts;
        copts.add_generation_prompt = true;
        const nlohmann::json* ctk = (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
            ? &body["chat_template_kwargs"] : nullptr;
        if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
            copts.enable_thinking = body["enable_thinking"].get<bool>();
        } else if (ctk && ctk->contains("enable_thinking") && (*ctk)["enable_thinking"].is_boolean()) {
            copts.enable_thinking = (*ctk)["enable_thinking"].get<bool>();
        }
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            copts.reasoning_effort = body["reasoning_effort"].get<std::string>();
        } else if (ctk && ctk->contains("reasoning_effort") && (*ctk)["reasoning_effort"].is_string()) {
            copts.reasoning_effort = (*ctk)["reasoning_effort"].get<std::string>();
        }
        if (client_think == 0 && cfg_.think_budget_from_effort) {
            client_think = effort_think_budget(copts.reasoning_effort, max_tokens);
        }
        if (body.contains("preserve_thinking") && body["preserve_thinking"].is_boolean()) {
            copts.preserve_thinking = body["preserve_thinking"].get<bool>();
        } else if (ctk && ctk->contains("preserve_thinking") && (*ctk)["preserve_thinking"].is_boolean()) {
            copts.preserve_thinking = (*ctk)["preserve_thinking"].get<bool>();
        }
        nlohmann::json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : nlohmann::json::array();
        const bool allow_parallel = parse_allow_parallel_tool_calls(body, /*is_anthropic=*/false);
        const int max_tools_cap = allow_parallel ? 0 : 1;

        std::vector<int64_t> prompt_ids;
        bool start_in_think = true;
        std::vector<float> visual_rows;
        std::vector<VisualGrid> visual_grids;
        bool has_visuals = false;
        double visual_ms = 0.0; // decode + vision-tower time of this request
        ToolChoiceSpec tool_choice;
        std::vector<int64_t> forced_tool_ids;
        std::string forced_tool_text;
        bool prefill_forced_tool = false;
        auto cg = std::make_shared<ConstrainedDecoding>();
        try {
            tool_choice = parse_tool_choice(body, tools, /*is_anthropic=*/false);
            apply_tool_choice_to_tools(tool_choice, tools);
            std::string eff = Qwen4ChatEncoder::normalize_thinking_controls(copts.enable_thinking, copts.reasoning_effort);
            start_in_think = (eff != "off");
            cg->configure(tok_, body, tools, tool_choice, start_in_think);
            nlohmann::json render_msgs = body["messages"];
            if (count_visual_blocks(body["messages"]) > 0) {
                if (!vision_ || !vision_->loaded()) throw VisionUnavailable{};
                const auto tv0 = std::chrono::steady_clock::now();
                has_visuals = prepare_visuals(body["messages"], render_msgs, visual_rows, visual_grids);
                visual_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            }
            prompt_ids = chat_.render_tokens(render_msgs, tools, copts);
            if (tool_choice.forces_tool()) {
                forced_tool_text = tool_choice.forced_prefix();
                for (const auto& seg : tool_choice.forced_segments()) {
                    auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
                    forced_tool_ids.insert(forced_tool_ids.end(), piece.begin(), piece.end());
                }
                if (!start_in_think && !forced_tool_ids.empty()) {
                    prompt_ids.insert(prompt_ids.end(), forced_tool_ids.begin(), forced_tool_ids.end());
                    prefill_forced_tool = true;
                }
            }
        } catch (const VisionUnavailable&) {
            ++err_count_;
            res.status = 400;
            respond_invalid_visual(res, "image/video input is not available: the vision tower is not loaded "
                                        "on this server (start without --no-vision and with a multimodal model)",
                                   "vision_unavailable", /*is_anthropic=*/false);
            return;
        } catch (const VisualSourceError& e) {
            ++err_count_;
            std::fprintf(stderr, "[Vision] rejected visual input: %s\n", e.what());
            res.status = 400;
            respond_invalid_visual(res, e.client_message(), "invalid_image", /*is_anthropic=*/false);
            return;
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        const int max_ctx = effective_max_ctx();
        if (prompt_ids.empty()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "Rendered prompt is empty"}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
            ++err_count_;
            res.status = 400;
            std::string msg = "This model's maximum context length is " + std::to_string(max_ctx) +
                              " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) +
                              " tokens. Please reduce the length of the messages or compact the conversation.";
            res.set_content(nlohmann::json{{"error", {
                {"message", msg},
                {"type", "invalid_request_error"},
                {"param", "messages"},
                {"code", "context_length_exceeded"}
            }}}.dump(), "application/json");
            return;
        }
        // Gracefully cap max_tokens to remaining context headroom so decode never throws at max_ctx
        const int rem_ctx = max_ctx - static_cast<int>(prompt_ids.size());
        max_tokens = std::min(max_tokens, std::max(1, rem_ctx));

        const uint64_t rseq = ++req_count_;
        const std::string req_id = make_req_id(rseq);
        const std::string call_prefix = "call_" + std::to_string(rseq) + "_";
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        if (!stream) {
            const bool can_batch = (scheduler_ != nullptr) &&
                                   (engine_.max_batch_slots() > 1) &&
                                   !has_visuals &&
                                   !lp_req.enabled &&
                                   !cg->active() &&
                                   forced_tool_ids.empty() &&
                                   (think_limit(cfg_.think_budget, client_think, max_tokens) == 0) &&
                                   (static_cast<int>(prompt_ids.size()) + max_tokens + 16 <= engine_.slot_kv_cap());
            if (can_batch) {
                try {
                    auto t_start = std::chrono::steady_clock::now();
                    auto job = std::make_shared<BatchJob>();
                    job->prompt_ids = std::move(prompt_ids);
                    job->system_prefix_len = static_cast<int>(chat_.system_prefix_len(job->prompt_ids.data(), job->prompt_ids.size()));
                    job->tenant_salt = req_tenant_salt;
                    job->sp.temperature = temperature;
                    job->sp.top_p = top_p;
                    job->sp.top_k = top_k;
                    job->sp.seed = seed;
                    job->max_tokens = max_tokens;
                    job->has_explicit_seed = has_explicit_seed;
                    job->is_anthropic = false;
                    job->rseq = rseq;

                    scheduler_->submit(job);

                    ThinkSplit splitter(start_in_think);
                    Utf8StreamDecoder utf8;
                    std::string acc_reasoning, acc_content;
                    if (prefill_forced_tool) acc_content = forced_tool_text;
                    std::string finish_reason = "length";
                    int out_tokens = 0;
                    std::vector<int64_t> gen_ids;
                    auto t_prefill = t_start;

                    int64_t tok_id = 0;
                    while (job->pop_next(tok_id)) {
                        if (out_tokens == 0) t_prefill = std::chrono::steady_clock::now();
                        if (req.is_connection_closed()) {
                            finish_reason = "stop";
                            job->cancel.store(true, std::memory_order_release);
                            scheduler_->wake();
                            break;
                        }
                        ++out_tokens;
                        telemetry_.add_output_tokens(1);
                        if (tok_.is_stop_token(tok_id)) {
                            finish_reason = "stop";
                            job->cancel.store(true, std::memory_order_release);
                            scheduler_->wake();
                            break;
                        }
                        gen_ids.push_back(tok_id);
                        std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                        auto [dr, dc] = splitter.feed(piece);
                        acc_reasoning += dr;
                        acc_content += dc;
                        size_t cut = std::string::npos;
                        if (!stops.empty() && has_stop_match(acc_content, stops, cut)) {
                            acc_content.resize(cut);
                            finish_reason = "stop";
                            job->cancel.store(true, std::memory_order_release);
                            scheduler_->wake();
                            break;
                        }
                        if (out_tokens >= max_tokens || hf::has_token_repeat_loop(gen_ids)) {
                            if (out_tokens < max_tokens) finish_reason = "stop";
                            job->cancel.store(true, std::memory_order_release);
                            scheduler_->wake();
                            break;
                        }
                    }

                    std::string rem = utf8.flush();
                    if (!rem.empty()) {
                        auto [dr, dc] = splitter.feed(rem);
                        acc_reasoning += dr;
                        acc_content += dc;
                    }
                    auto [fr, fc] = splitter.finish();
                    acc_reasoning += fr;
                    acc_content += fc;

                    auto t_end = std::chrono::steady_clock::now();
                    int restored = 0, spec_steps = 0, spec_accepted = 0, m1_steps = 0, batch_steps = 0, prefix_first_diff = -1;
                    double prefill_ms = 0.0;
                    {
                        std::lock_guard<std::mutex> jlk(job->mtx);
                        restored = job->restored_tokens;
                        prefill_ms = job->prefill_ms > 0.0 ? job->prefill_ms : std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                        spec_steps = job->spec_steps;
                        spec_accepted = job->spec_accepted;
                        m1_steps = job->m1_steps;
                        batch_steps = job->batch_steps;
                        prefix_first_diff = job->prefix_first_diff;
                    }
                    double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                    double dec_tps = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                    std::string clean_content;
                    nlohmann::json tool_calls;
                    parse_tool_calls_if_enabled(acc_content, clean_content, tool_calls, tools, call_prefix);
                    enforce_tool_call_cap(tool_calls, allow_parallel);
                    if (!tool_calls.empty()) finish_reason = "tool_calls";

                    nlohmann::json msg = {{"role", "assistant"}, {"content", clean_content}};
                    if (!acc_reasoning.empty()) msg["reasoning_content"] = acc_reasoning;
                    if (!tool_calls.empty()) msg["tool_calls"] = tool_calls;

                    nlohmann::json resp = {
                        {"id", req_id}, {"object", "chat.completion"}, {"created", created}, {"model", cfg_.model_id},
                        {"choices", {{{"index", 0}, {"message", msg}, {"finish_reason", finish_reason}}}},
                        {"usage", make_openai_usage(job->prompt_ids.size(), out_tokens, restored)},
                        {"timings", {
                            {"prompt_ms", prefill_ms}, {"visual_ms", visual_ms},
                            {"prompt_per_second", job->prompt_ids.size() * 1000.0 / std::max(prefill_ms, 0.001)},
                            {"predicted_ms", decode_ms}, {"predicted_per_second", dec_tps},
                            {"prefix_cached_tokens", restored},
                            {"spec_steps", spec_steps}, {"m1_steps", m1_steps}, {"batch_steps", batch_steps},
                            {"avg_accepted", spec_steps > 0 ? double(spec_accepted) / spec_steps : 0.0}
                        }}
                    };
                    res.set_header("X-Nefon-Prefix-First-Diff", std::to_string(prefix_first_diff));
                    http_common::set_nefon_telemetry_headers(
                        res, restored > 0 ? static_cast<size_t>(restored) : 0,
                        restored > 0 ? "hit" : ("mismatch_at_" + std::to_string(prefix_first_diff)),
                        static_cast<uint64_t>(spec_accepted), static_cast<uint64_t>(spec_steps));
                    set_prefix_hit_extra_headers(res, job->prompt_ids.size(), restored);
                    res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                    record_request(job->prompt_ids.size(), restored, out_tokens, prefill_ms, decode_ms,
                                   spec_steps, spec_accepted, m1_steps + batch_steps, finish_reason, false, 0,
                                   rseq, "openai", false);
                    std::fprintf(stderr,
                        "[Req #%llu] in=%zu(hit=%d %s) out=%d dec=%.1f tok/s | prefill=%.0fms | spec=%d m1=%d bat=%d acc=%.2f | T=%.2f stream=0\n",
                        static_cast<unsigned long long>(rseq), job->prompt_ids.size(), restored,
                        prefix_hit_log_tag(job->prompt_ids.size(), restored).c_str(), out_tokens, dec_tps, prefill_ms,
                        spec_steps, m1_steps, batch_steps,
                        spec_steps > 0 ? double(spec_accepted) / spec_steps : 0.0, double(job->sp.temperature));
                } catch (const RequestCancelled&) {
                    ++stats_.cancelled;
                    std::fprintf(stderr, "[Req #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
                } catch (const std::exception& e) {
                    ++err_count_;
                    std::fprintf(stderr, "[Req #%llu ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                    res.status = 500;
                    res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump(), "application/json");
                }
                return;
            }
            ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
            BusyGuard bg(busy_);
            try {
                auto t_start = std::chrono::steady_clock::now();
                LiveTelemetry::ActiveGuard tguard(telemetry_);
                telemetry_.begin_prefill(rseq, false, prompt_ids.size());
                VisualOverrideGuard vguard(engine_);
                if (has_visuals && !visual_rows.empty()) {
                    vguard.arm(); // from here every exit path clears both engine overrides
                    apply_visual_override(prompt_ids, visual_rows, visual_grids);
                }
                CancelScope cancel(engine_, [&req] { return req.is_connection_closed(); });
                GuestScope guest(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                 static_cast<int>(prompt_ids.size()) + max_tokens + 16, req_tenant_salt);
                update_prefix_first_diff(last_prompt_tokens_, last_prompt_tenant_salt_, last_prefix_first_diff_,
                                         tok_, prompt_ids, req_tenant_salt);
                if (engine_.has_photon() && hf::atomic_tool_schema_enabled() && prompt_ids.size() >= 4096) {
                    engine_.set_next_pinned_exact_ranges(
                        hf::build_atomic_tool_pin_ranges_from_tokens(
                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            [&](int64_t id) { return tok_.decode_one(id, false); },
                            std::max(512, engine_.config().photon_front_exact)));
                }
                if (engine_.has_photon() && engine_.config().photon_entropy_gate &&
                    hf::photon_entropy_gate_env_enabled() &&
                    prompt_ids.size() >= static_cast<size_t>(engine_.config().photon_threshold)) {
                    engine_.set_next_photon_structural_ratios(
                        hf::photon_classify_structural_from_tokens(
                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            [&](int64_t id) { return tok_.decode_one(id, false); }));
                }
                const int restored = engine_.prefill_with_prefix_cache(
                    prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                    /*compute_logits=*/true, /*save_imprints=*/!has_visuals,
                    /*use_prefix_cache=*/!has_visuals,
                    static_cast<int>(chat_.system_prefix_len(prompt_ids.data(), prompt_ids.size())),
                    req_tenant_salt);
                vguard.clear();
                telemetry_.mark_prefill_done(restored > 0 ? static_cast<size_t>(restored) : 0, 0);

                auto think = ThinkBudget::make(start_in_think, cfg_.think_budget, client_think, max_tokens, tok_);
                auto force_tool = ToolChoiceForce::make(start_in_think, forced_tool_ids, tok_);
                ThinkSplit splitter(start_in_think);
                Utf8StreamDecoder utf8;
                std::string acc_reasoning, acc_content, acc_raw;
                if (prefill_forced_tool) acc_content = forced_tool_text;
                std::string finish_reason = "length";
                int out_tokens = 0;
                std::vector<int64_t> gen_ids;
                std::vector<float> lp_logits_buf;
                std::vector<TokenLogprobEntry> token_logprobs;
                auto capture_token_logprob = [&](int64_t tok_id) {
                    if (!lp_req.enabled || tok_.is_stop_token(tok_id)) return;
                    engine_.copy_last_logits_to_host(lp_logits_buf);
                    token_logprobs.push_back(compute_token_logprob_from_logits(
                        lp_logits_buf.data(), ModelConfig::VOCAB_SIZE, tok_id, lp_req.top_logprobs));
                };

                SamplingParams sp{};
                sp.temperature = temperature;
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.seed = seed;

                auto emit_token = [&](int64_t tok_id) -> bool {
                    if (req.is_connection_closed()) { finish_reason = "stop"; return false; }
                    ++out_tokens;
                    telemetry_.add_output_tokens(1);
                    think.observe(tok_id);
                    cg->observe(tok_id);
                    force_tool.observe(tok_id);
                    if (tok_.is_stop_token(tok_id)) {
                        finish_reason = "stop";
                        return false;
                    }
                    gen_ids.push_back(tok_id);
                    std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                    acc_raw += piece;
                    auto [dr, dc] = splitter.feed(piece);
                    acc_reasoning += dr;
                    acc_content += dc;
                    size_t cut = std::string::npos;
                    if (!stops.empty() && has_stop_match(acc_content, stops, cut)) {
                        acc_content.resize(cut);
                        finish_reason = "stop";
                        return false;
                    }
                    if (hf::has_token_repeat_loop(gen_ids)) {
                        if (think.trigger_loop_exit()) return out_tokens < max_tokens;
                        finish_reason = "stop";
                        return false;
                    }
                    return out_tokens < max_tokens;
                };

                int64_t first_id = cg->sample_next(engine_, sp, 0);
                capture_token_logprob(first_id);
                auto t_prefill = std::chrono::steady_clock::now();
                bool cont = emit_token(first_id);
                uint64_t step_ctr = 1;
                int64_t pending = first_id;
                if (cont && force_tool.due()) {
                    cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                }

                // Self-tuning DFly2 adaptive controller: active across ALL temperatures (Prose, Vietnamese,
                // <think> reasoning, Coding, JSON) with dynamic K ladder (5 <-> 3 <-> 2 <-> M=1 CUDA Graph)!
                AdaptiveSpecController spec;
                const int spec_bucket = AdaptiveSpecController::context_bucket(prompt_ids.size());
                spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                          static_cast<int>(prompt_ids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                const bool gaad_lite_on = gaad_lite_enabled();
                GaaDLiteDrafter gaad_drafter = make_gaad_drafter(tok_, tools, tool_choice, gaad_lite_on);
                while (cont) {
                    if (engine_.seq_len() + 1 > max_ctx) {
                        finish_reason = "length";
                        break;
                    }
                    auto ts0 = std::chrono::steady_clock::now();
                    const int spec_room = engine_.speculative_room(max_ctx, pending);
                    const int gaad_room = max_ctx - engine_.seq_len() - 1;
                    const int64_t gaad_pos = engine_.seq_len();
                    std::vector<int64_t> gaad_draft;
                    if (gaad_lite_on && !lp_req.enabled && !cg->active() && gaad_room >= 1) {
                        gaad_draft = gaad_drafter.draft(acc_content,
                            std::min(gaad_room, GaaDLiteDrafter::kMaxDraftTokens), gaad_pos);
                    }
                    const int64_t spec_stop = gaad_lite_on ? force_tool.stop_token() : -1;
                    const bool can_spec = !lp_req.enabled && (gaad_lite_on || !force_tool.active()) && !cg->active() &&
                                          (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                    if (!gaad_draft.empty()) {
                        auto r = engine_.decode_step_speculative_external(pending, gaad_draft.data(),
                            static_cast<int>(gaad_draft.size()), sp, step_ctr++, spec_stop);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        for (int j = 0; j < r.num_emitted && cont; ++j) {
                            cont = emit_token(r.emitted_tokens[j]);
                        }
                        pending = r.emitted_tokens[r.num_emitted - 1];
                        gaad_drafter.observe(gaad_pos, r.num_accepted_drafts);
                        spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                    } else if (can_spec) {
                        const int k_req = std::min(spec.cur_k, spec_room);
                        auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++, spec_stop);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        for (int j = 0; j < r.num_emitted && cont; ++j) {
                            cont = emit_token(r.emitted_tokens[j]);
                        }
                        pending = r.emitted_tokens[r.num_emitted - 1];
                        if (r.skipped_to_m1) spec.observe_m1(step_ms, had_oh);
                        else                 spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                    } else {
                        engine_.forward_tokens(&pending, 1, true);
                        pending = cg->sample_next(engine_, sp, step_ctr++);
                        capture_token_logprob(pending);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        cont = emit_token(pending);
                        spec.observe_m1(step_ms, had_oh);
                    }
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                    }
                    if (cont && think.due()) {
                        cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_token,
                                                 force_tool.consume_for_think_close());
                        spec.notify_phase_transition();
                    }
                }
                if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                std::string rem = utf8.flush();
                if (!rem.empty()) {
                    auto [dr, dc] = splitter.feed(rem);
                    acc_reasoning += dr;
                    acc_content += dc;
                }
                auto [fr, fc] = splitter.finish();
                acc_reasoning += fr;
                acc_content += fc;

                auto t_end = std::chrono::steady_clock::now();

                double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                std::string clean_content;
                nlohmann::json tool_calls;
                parse_tool_calls_if_enabled(acc_content, clean_content, tool_calls, tools, call_prefix);
                enforce_tool_call_cap(tool_calls, allow_parallel);
                if (!tool_calls.empty()) finish_reason = "tool_calls";

                nlohmann::json msg = {{"role", "assistant"}, {"content", clean_content}};
                if (!acc_reasoning.empty()) msg["reasoning_content"] = acc_reasoning;
                if (!tool_calls.empty()) msg["tool_calls"] = tool_calls;

                nlohmann::json choice0 = {
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", finish_reason}
                };
                if (lp_req.enabled) {
                    choice0["logprobs"] = format_chat_logprobs_json(
                        token_logprobs, [&](int64_t id) { return tok_.decode_one(id, false); });
                }

                nlohmann::json resp = {
                    {"id", req_id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", cfg_.model_id},
                    {"choices", nlohmann::json::array({std::move(choice0)})},
                    {"usage", make_openai_usage(prompt_ids.size(), out_tokens, restored)},
                    {"timings", {
                        {"prompt_ms", prefill_ms},
                        {"visual_ms", visual_ms},
                        {"prompt_per_second", prompt_ids.size() * 1000.0 / std::max(prefill_ms, 0.001)},
                        {"predicted_ms", decode_ms},
                        {"predicted_per_second", dec_tps},
                        {"prefix_cached_tokens", restored},
                        {"spec_steps", spec.total_spec_steps},
                        {"m1_steps", spec.total_m1_steps},
                        {"avg_accepted", spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0}
                    }}
                };
                const int pfd = last_prefix_first_diff_.load(std::memory_order_relaxed);
                res.set_header("X-Nefon-Prefix-First-Diff", std::to_string(pfd));
                http_common::set_nefon_telemetry_headers(
                    res, restored > 0 ? static_cast<size_t>(restored) : 0,
                    restored > 0 ? "hit" : ("mismatch_at_" + std::to_string(pfd)),
                    static_cast<uint64_t>(spec.total_accepted), static_cast<uint64_t>(spec.total_spec_steps));
                set_prefix_hit_extra_headers(res, prompt_ids.size(), restored);
                res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                record_request(prompt_ids.size(), restored, out_tokens, prefill_ms, decode_ms,
                               spec.total_spec_steps, spec.total_accepted, spec.total_m1_steps, finish_reason, think.fired, think.used,
                               rseq, "openai", false);
                std::fprintf(stderr,
                    "[Req #%llu] in=%zu(hit=%d %s) out=%d dec=%.1f tok/s | prefill=%.0fms | spec=%d m1=%d acc=%.2f | T=%.2f stream=0%s\n",
                    static_cast<unsigned long long>(rseq), prompt_ids.size(), restored,
                    prefix_hit_log_tag(prompt_ids.size(), restored).c_str(), out_tokens, dec_tps, prefill_ms,
                    spec.total_spec_steps, spec.total_m1_steps,
                    spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0,
                    double(sp.temperature), visual_ms_tag(has_visuals, visual_ms).c_str());
            if (has_visuals) std::fprintf(stderr, "[Req #%llu] visual: decode+embed %.0fms\n", static_cast<unsigned long long>(rseq), visual_ms);
            } catch (const RequestCancelled&) {
                ++stats_.cancelled;
                std::fprintf(stderr, "[Req #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
            } catch (const std::exception& e) {
                ++err_count_;
                std::fprintf(stderr, "[Req #%llu ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                res.status = 500;
                res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump(), "application/json");
            }
            return;
        }

        // Streaming SSE response (share prompt_ids & tools via shared_ptr to avoid copying multi-MB vectors)
        auto sp_prompt = std::make_shared<std::vector<int64_t>>(std::move(prompt_ids));
        auto sp_tools  = std::make_shared<nlohmann::json>(std::move(tools));
        auto sp_stops  = std::make_shared<std::vector<std::string>>(std::move(stops));
        auto sp_forced_ids = std::make_shared<std::vector<int64_t>>(std::move(forced_tool_ids));
        auto sp_visual_rows = std::make_shared<std::vector<float>>(std::move(visual_rows));
        auto sp_visual_grids = std::make_shared<std::vector<VisualGrid>>(std::move(visual_grids));
        const bool has_visuals_stream = has_visuals;
        res.set_chunked_content_provider("text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) {
                const bool can_batch = (scheduler_ != nullptr) &&
                                       (engine_.max_batch_slots() > 1) &&
                                       !has_visuals_stream &&
                                       !lp_req.enabled &&
                                       !cg->active() &&
                                       sp_forced_ids->empty() &&
                                       (think_limit(cfg_.think_budget, client_think, max_tokens) == 0) &&
                                       (static_cast<int>(sp_prompt->size()) + max_tokens + 16 <= engine_.slot_kv_cap());
                if (can_batch) {
                    bool completed = false;
                    try {
                        const auto& pids = *sp_prompt;
                        const auto& tdefs = *sp_tools;
                        const auto& stop_list = *sp_stops;

                        auto job = std::make_shared<BatchJob>();
                        job->prompt_ids = pids;
                        job->system_prefix_len = static_cast<int>(chat_.system_prefix_len(pids.data(), pids.size()));
                        job->tenant_salt = req_tenant_salt;
                        job->sp.temperature = temperature;
                        job->sp.top_p = top_p;
                        job->sp.top_k = top_k;
                        job->sp.seed = seed;
                        job->max_tokens = max_tokens;
                        job->has_explicit_seed = has_explicit_seed;
                        job->is_anthropic = false;
                        job->rseq = rseq;

                        auto t_start = std::chrono::steady_clock::now();
                        scheduler_->submit(job);

                        ToolCallStreamParser tc_parser(tdefs, call_prefix, tdefs.is_array() && !tdefs.empty(), max_tools_cap);
                        ThinkSplit splitter(start_in_think);
                        Utf8StreamDecoder utf8;
                        std::string finish_reason = "length";
                        StreamingStopWindow stop_win(stop_list);
                        auto t_prefill = t_start;
                        auto steady_now_ms = []() -> int64_t {
                            return std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
                        };
                        SseKeepAlive keep_alive(steady_now_ms(), 2000);
                        std::string sse_buf;
                        sse_buf.reserve(4096);
                        auto queue_sse = [&](const nlohmann::json& chunk) {
                            sse_buf += "data: ";
                            sse_buf += chunk.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                            sse_buf += "\n\n";
                        };
                        auto flush_sse = [&]() {
                            if (!sink.is_writable()) return;
                            const int64_t now_ms = steady_now_ms();
                            if (!sse_buf.empty()) {
                                sink.write(sse_buf.data(), sse_buf.size());
                                sse_buf.clear();
                                keep_alive.mark_emitted(now_ms);
                            } else if (keep_alive.due(now_ms, tc_parser.is_buffering())) {
                                const char* ping = SseKeepAlive::openai_ping_frame();
                                sink.write(ping, std::char_traits<char>::length(ping));
                                keep_alive.mark_emitted(now_ms);
                            }
                        };
                        auto emit_content_delta = [&](const std::string& txt) {
                            if (txt.empty()) return;
                            queue_sse({
                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", cfg_.model_id},
                                {"choices", {{{"index", 0}, {"delta", {{"content", txt}}}, {"finish_reason", nullptr}}}}
                            });
                        };
                        auto emit_tool_delta = [&](const nlohmann::json& tc) {
                            queue_sse({
                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", cfg_.model_id},
                                {"choices", {{{"index", 0}, {"delta", {{"tool_calls", nlohmann::json::array({tc})}}}, {"finish_reason", nullptr}}}}
                            });
                        };

                        int out_tokens = 0;
                        bool sent_role = false;
                        std::vector<int64_t> gen_ids;
                        int64_t tok_id = 0;
                        while (job->pop_next(tok_id)) {
                            if (!sent_role) {
                                t_prefill = std::chrono::steady_clock::now();
                                queue_sse({
                                    {"id", req_id}, {"object", "chat.completion.chunk"},
                                    {"created", created}, {"model", cfg_.model_id},
                                    {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}}}
                                });
                                if (prefill_forced_tool) {
                                    tc_parser.feed(forced_tool_text, emit_content_delta, emit_tool_delta);
                                }
                                sent_role = true;
                            }
                            if (!sink.is_writable()) {
                                finish_reason = "stop";
                                job->cancel.store(true, std::memory_order_release);
                                scheduler_->wake();
                                break;
                            }
                            ++out_tokens;
                            telemetry_.add_output_tokens(1);
                            if (tok_.is_stop_token(tok_id)) {
                                finish_reason = "stop";
                                job->cancel.store(true, std::memory_order_release);
                                scheduler_->wake();
                                break;
                            }
                            gen_ids.push_back(tok_id);
                            std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                            bool keep_going = (out_tokens < max_tokens);
                            if (!piece.empty()) {
                                auto [dr, dc] = splitter.feed(piece);
                                if (!dr.empty()) {
                                    queue_sse({
                                        {"id", req_id}, {"object", "chat.completion.chunk"},
                                        {"created", created}, {"model", cfg_.model_id},
                                        {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", dr}}}, {"finish_reason", nullptr}}}}
                                    });
                                }
                                if (!dc.empty()) {
                                    std::string safe_dc = dc;
                                    bool hit_stop = stop_win.active() && stop_win.feed(dc, safe_dc);
                                    if (!safe_dc.empty()) tc_parser.feed(safe_dc, emit_content_delta, emit_tool_delta);
                                    if (hit_stop) { finish_reason = "stop"; keep_going = false; }
                                    if (tc_parser.reached_tool_cap()) { finish_reason = "tool_calls"; keep_going = false; }
                                }
                            }
                            if (keep_going && hf::has_token_repeat_loop(gen_ids)) {
                                finish_reason = "stop";
                                keep_going = false;
                            }
                            flush_sse();
                            if (!keep_going) {
                                job->cancel.store(true, std::memory_order_release);
                                scheduler_->wake();
                                break;
                            }
                        }

                        std::string rem = utf8.flush();
                        if (!rem.empty()) {
                            auto [dr, dc] = splitter.feed(rem);
                            if (!dr.empty()) {
                                queue_sse({
                                    {"id", req_id}, {"object", "chat.completion.chunk"},
                                    {"created", created}, {"model", cfg_.model_id},
                                    {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", dr}}}, {"finish_reason", nullptr}}}}
                                });
                            }
                            if (!dc.empty()) tc_parser.feed(dc, emit_content_delta, emit_tool_delta);
                        }
                        auto [fr, fc] = splitter.finish();
                        if (!fr.empty()) {
                            queue_sse({
                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", cfg_.model_id},
                                {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", fr}}}, {"finish_reason", nullptr}}}}
                            });
                        }
                        if (!fc.empty()) {
                            std::string safe_fc = fc;
                            if (stop_win.active()) stop_win.feed(fc, safe_fc);
                            if (!safe_fc.empty()) tc_parser.feed(safe_fc, emit_content_delta, emit_tool_delta);
                        }
                        if (stop_win.active()) {
                            std::string tail_stop = stop_win.flush();
                            if (!tail_stop.empty()) tc_parser.feed(tail_stop, emit_content_delta, emit_tool_delta);
                        }
                        tc_parser.finish(emit_content_delta, emit_tool_delta);
                        flush_sse();
                        if (tc_parser.emitted_any_tool()) finish_reason = "tool_calls";

                        auto t_end = std::chrono::steady_clock::now();
                        int restored = 0, spec_steps = 0, spec_accepted = 0, m1_steps = 0, batch_steps = 0;
                        double prefill_ms = 0.0;
                        {
                            std::lock_guard<std::mutex> jlk(job->mtx);
                            restored = job->restored_tokens;
                            prefill_ms = job->prefill_ms > 0.0 ? job->prefill_ms : std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                            spec_steps = job->spec_steps;
                            spec_accepted = job->spec_accepted;
                            m1_steps = job->m1_steps;
                            batch_steps = job->batch_steps;
                        }
                        double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                        double dec_tps = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", finish_reason}}}},
                            {"usage", make_openai_usage(pids.size(), out_tokens, restored)},
                            {"timings", {
                                {"prompt_ms", prefill_ms}, {"visual_ms", visual_ms},
                                {"predicted_ms", decode_ms}, {"predicted_per_second", dec_tps},
                                {"prefix_cached_tokens", restored},
                                {"spec_steps", spec_steps}, {"m1_steps", m1_steps}, {"batch_steps", batch_steps},
                                {"avg_accepted", spec_steps > 0 ? double(spec_accepted) / spec_steps : 0.0}
                            }}
                        });
                        flush_sse();
                        if (sink.is_writable()) {
                            const std::string done_s = "data: [DONE]\n\n";
                            sink.write(done_s.data(), done_s.size());
                        }
                        sink.done();
                        completed = true;
                        record_request(pids.size(), restored, out_tokens, prefill_ms, decode_ms,
                                       spec_steps, spec_accepted, m1_steps + batch_steps, finish_reason, false, 0,
                                       rseq, "openai", true);
                        std::fprintf(stderr,
                            "[Req #%llu] in=%zu(hit=%d %s) out=%d dec=%.1f tok/s | prefill=%.0fms | spec=%d m1=%d bat=%d acc=%.2f | T=%.2f stream=1\n",
                            static_cast<unsigned long long>(rseq), pids.size(), restored,
                            prefix_hit_log_tag(pids.size(), restored).c_str(), out_tokens, dec_tps, prefill_ms,
                            spec_steps, m1_steps, batch_steps,
                            spec_steps > 0 ? double(spec_accepted) / spec_steps : 0.0, double(job->sp.temperature));
                    } catch (const RequestCancelled&) {
                        ++stats_.cancelled;
                        std::fprintf(stderr, "[Req #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
                        sink.done();
                    } catch (const std::exception& e) {
                        ++err_count_;
                        std::fprintf(stderr, "[Req #%llu SSE ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                        if (sink.is_writable()) {
                            std::string err_sse = "data: " + nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump() + "\n\ndata: [DONE]\n\n";
                            sink.write(err_sse.data(), err_sse.size());
                        }
                        sink.done();
                    }
                    return completed;
                }
                ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
                BusyGuard bg(busy_);
                // A chunked provider that returns false makes httplib treat the response as
                // cancelled and drop the keep-alive connection after the last byte. Only a
                // cancelled or failed stream does that; a completed one returns true.
                bool completed = false;
                try {
                    const auto& pids = *sp_prompt;
                    const auto& tdefs = *sp_tools;
                    const auto& stop_list = *sp_stops;

                    ToolCallStreamParser tc_parser(tdefs, call_prefix, tdefs.is_array() && !tdefs.empty(), max_tools_cap);
                    auto think = ThinkBudget::make(start_in_think, cfg_.think_budget, client_think, max_tokens, tok_);
                    auto force_tool = ToolChoiceForce::make(start_in_think, *sp_forced_ids, tok_);
                    ThinkSplit splitter(start_in_think);
                    Utf8StreamDecoder utf8;
                    std::string finish_reason = "length";
                    StreamingStopWindow stop_win(stop_list);
                    auto t_prefill = std::chrono::steady_clock::now();
                    auto steady_now_ms = []() -> int64_t {
                        return std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                    };
                    SseKeepAlive keep_alive(steady_now_ms(), 2000);

                    std::string sse_buf;
                    sse_buf.reserve(4096);
                    auto queue_sse = [&](const nlohmann::json& chunk) {
                        sse_buf += "data: ";
                        sse_buf += chunk.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                        sse_buf += "\n\n";
                    };
                    auto flush_sse = [&]() {
                        if (!sink.is_writable()) return;
                        const int64_t now_ms = steady_now_ms();
                        if (!sse_buf.empty()) {
                            sink.write(sse_buf.data(), sse_buf.size());
                            sse_buf.clear();
                            keep_alive.mark_emitted(now_ms);
                        } else if (keep_alive.due(now_ms, tc_parser.is_buffering())) {
                            const char* ping = SseKeepAlive::openai_ping_frame();
                            sink.write(ping, std::char_traits<char>::length(ping));
                            keep_alive.mark_emitted(now_ms);
                        }
                    };
                    auto write_sse = [&](const nlohmann::json& chunk) {
                        queue_sse(chunk);
                        flush_sse();
                    };

                    auto t_start = std::chrono::steady_clock::now();
                    LiveTelemetry::ActiveGuard tguard(telemetry_);
                    telemetry_.begin_prefill(rseq, false, pids.size());
                    VisualOverrideGuard vguard(engine_);
                    if (has_visuals_stream && !sp_visual_rows->empty()) {
                        vguard.arm(); // from here every exit path clears both engine overrides
                        apply_visual_override(pids, *sp_visual_rows, *sp_visual_grids);
                    }
                    CancelScope cancel(engine_, [&sink] { return !sink.is_writable(); });
                    GuestScope guest(engine_, pids.data(), static_cast<int>(pids.size()),
                                     static_cast<int>(pids.size()) + max_tokens + 16, req_tenant_salt);
                    update_prefix_first_diff(last_prompt_tokens_, last_prompt_tenant_salt_, last_prefix_first_diff_,
                                             tok_, pids, req_tenant_salt);
                    if (engine_.has_photon() && hf::atomic_tool_schema_enabled() && pids.size() >= 4096) {
                        engine_.set_next_pinned_exact_ranges(
                            hf::build_atomic_tool_pin_ranges_from_tokens(
                                pids.data(), static_cast<int>(pids.size()),
                                [&](int64_t id) { return tok_.decode_one(id, false); },
                                std::max(512, engine_.config().photon_front_exact)));
                    }
                    if (engine_.has_photon() && engine_.config().photon_entropy_gate &&
                        hf::photon_entropy_gate_env_enabled() &&
                        pids.size() >= static_cast<size_t>(engine_.config().photon_threshold)) {
                        engine_.set_next_photon_structural_ratios(
                            hf::photon_classify_structural_from_tokens(
                                pids.data(), static_cast<int>(pids.size()),
                                [&](int64_t id) { return tok_.decode_one(id, false); }));
                    }
                    const int restored = engine_.prefill_with_prefix_cache(
                        pids.data(), static_cast<int>(pids.size()),
                        /*compute_logits=*/true, /*save_imprints=*/!has_visuals_stream,
                        /*use_prefix_cache=*/!has_visuals_stream,
                        static_cast<int>(chat_.system_prefix_len(pids.data(), pids.size())),
                        req_tenant_salt);
                    vguard.clear();
                    telemetry_.mark_prefill_done(restored > 0 ? static_cast<size_t>(restored) : 0, 0);
                    t_prefill = std::chrono::steady_clock::now();
                    int out_tokens = 0;

                    // Initial role delta
                    queue_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"},
                        {"created", created}, {"model", cfg_.model_id},
                        {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}}}
                    });

                    auto emit_content_delta = [&](const std::string& txt) {
                        if (txt.empty()) return;
                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", {{"content", txt}}}, {"finish_reason", nullptr}}}}
                        });
                    };
                    auto emit_tool_delta = [&](const nlohmann::json& tc) {
                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", {{"tool_calls", nlohmann::json::array({tc})}}}, {"finish_reason", nullptr}}}}
                        });
                    };
                    // (tc_parser already declared above)
                    if (prefill_forced_tool) {
                        tc_parser.feed(forced_tool_text, emit_content_delta, emit_tool_delta);
                    }
                    std::string gaad_content = prefill_forced_tool ? forced_tool_text : std::string{};
                    const bool gaad_lite_on = gaad_lite_enabled();
                    GaaDLiteDrafter gaad_drafter = make_gaad_drafter(tok_, tdefs, tool_choice, gaad_lite_on);

                    SamplingParams sp{};
                    sp.temperature = temperature;
                    sp.top_p = top_p;
                    sp.top_k = top_k;
                    sp.seed = seed;

                    std::vector<int64_t> gen_ids;
                    std::vector<float> lp_logits_buf;
                    bool has_pending_lp = false;
                    TokenLogprobEntry pending_lp;
                    auto capture_stream_logprob = [&](int64_t tok_id) {
                        has_pending_lp = false;
                        if (!lp_req.enabled || tok_.is_stop_token(tok_id)) return;
                        engine_.copy_last_logits_to_host(lp_logits_buf);
                        pending_lp = compute_token_logprob_from_logits(
                            lp_logits_buf.data(), ModelConfig::VOCAB_SIZE, tok_id, lp_req.top_logprobs);
                        has_pending_lp = true;
                    };
                    auto emit_sse_tok = [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) {
                            finish_reason = "stop";
                            return false;
                        }
                        ++out_tokens;
                        telemetry_.add_output_tokens(1);
                        think.observe(tok_id);
                        cg->observe(tok_id);
                        force_tool.observe(tok_id);
                        if (tok_.is_stop_token(tok_id)) {
                            finish_reason = "stop";
                            return false;
                        }
                        gen_ids.push_back(tok_id);
                        const bool emit_lp = has_pending_lp;
                        has_pending_lp = false;
                        nlohmann::json lp_chunk_obj;
                        if (emit_lp) {
                            lp_chunk_obj = {{"content", nlohmann::json::array({
                                format_chat_logprob_entry_json(
                                    pending_lp, [&](int64_t id) { return tok_.decode_one(id, false); })
                            })}};
                        }
                        std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                        bool emitted_lp_on_chunk = false;
                        if (!piece.empty()) {
                            auto [dr, dc] = splitter.feed(piece);
                            gaad_content += dc;
                            if (!dr.empty()) {
                                nlohmann::json c0 = {{"index", 0}, {"delta", {{"reasoning_content", dr}}}, {"finish_reason", nullptr}};
                                if (emit_lp && !emitted_lp_on_chunk) {
                                    c0["logprobs"] = lp_chunk_obj;
                                    emitted_lp_on_chunk = true;
                                }
                                queue_sse({
                                    {"id", req_id}, {"object", "chat.completion.chunk"},
                                    {"created", created}, {"model", cfg_.model_id},
                                    {"choices", nlohmann::json::array({std::move(c0)})}
                                });
                            }
                            if (!dc.empty()) {
                                std::string safe_dc = dc;
                                bool hit_stop = stop_win.active() && stop_win.feed(dc, safe_dc);
                                if (!safe_dc.empty()) {
                                    if (emit_lp && !emitted_lp_on_chunk && !tc_parser.is_buffering()) {
                                        auto emit_lp_content = [&](const std::string& txt) {
                                            if (txt.empty()) return;
                                            nlohmann::json c0 = {{"index", 0}, {"delta", {{"content", txt}}}, {"finish_reason", nullptr}};
                                            if (!emitted_lp_on_chunk) {
                                                c0["logprobs"] = lp_chunk_obj;
                                                emitted_lp_on_chunk = true;
                                            }
                                            queue_sse({
                                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                                {"created", created}, {"model", cfg_.model_id},
                                                {"choices", nlohmann::json::array({std::move(c0)})}
                                            });
                                        };
                                        tc_parser.feed(safe_dc, emit_lp_content, emit_tool_delta);
                                    } else {
                                        tc_parser.feed(safe_dc, emit_content_delta, emit_tool_delta);
                                    }
                                }
                                if (hit_stop) {
                                    finish_reason = "stop";
                                    return false;
                                }
                                if (tc_parser.reached_tool_cap()) {
                                    finish_reason = "tool_calls";
                                    return false;
                                }
                            }
                        }
                        if (emit_lp && !emitted_lp_on_chunk) {
                            queue_sse({
                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", cfg_.model_id},
                                {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"logprobs", lp_chunk_obj}, {"finish_reason", nullptr}}}}
                            });
                        }
                        if (hf::has_token_repeat_loop(gen_ids)) {
                            if (think.trigger_loop_exit()) return out_tokens < max_tokens;
                            finish_reason = "stop";
                            return false;
                        }
                        return out_tokens < max_tokens;
                    };

                    int64_t first_id = cg->sample_next(engine_, sp, 0);
                    capture_stream_logprob(first_id);
                    bool cont = emit_sse_tok(first_id);
                    flush_sse();
                    uint64_t step_ctr = 1;
                    int64_t pending = first_id;
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                        flush_sse();
                    }

                    AdaptiveSpecController spec;
                    const int spec_bucket = AdaptiveSpecController::context_bucket(pids.size());
                    spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                              static_cast<int>(pids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                    while (cont && sink.is_writable()) {
                        if (engine_.seq_len() + 1 > max_ctx) {
                            finish_reason = "length";
                            break;
                        }
                        auto ts0 = std::chrono::steady_clock::now();
                        const int spec_room = engine_.speculative_room(max_ctx, pending);
                        const int gaad_room = max_ctx - engine_.seq_len() - 1;
                        const int64_t gaad_pos = engine_.seq_len();
                        std::vector<int64_t> gaad_draft;
                        if (gaad_lite_on && !lp_req.enabled && !cg->active() && gaad_room >= 1) {
                            gaad_draft = gaad_drafter.draft(gaad_content,
                                std::min(gaad_room, GaaDLiteDrafter::kMaxDraftTokens), gaad_pos);
                        }
                        const int64_t spec_stop = gaad_lite_on ? force_tool.stop_token() : -1;
                        const bool can_spec = !lp_req.enabled && (gaad_lite_on || !force_tool.active()) && !cg->active() &&
                                              (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                        if (!gaad_draft.empty()) {
                            auto r = engine_.decode_step_speculative_external(pending, gaad_draft.data(),
                                static_cast<int>(gaad_draft.size()), sp, step_ctr++, spec_stop);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            for (int j = 0; j < r.num_emitted && cont; ++j) {
                                cont = emit_sse_tok(r.emitted_tokens[j]);
                            }
                            flush_sse();
                            pending = r.emitted_tokens[r.num_emitted - 1];
                            gaad_drafter.observe(gaad_pos, r.num_accepted_drafts);
                            spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                        } else if (can_spec) {
                            const int k_req = std::min(spec.cur_k, spec_room);
                            auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++, spec_stop);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            for (int j = 0; j < r.num_emitted && cont; ++j) {
                                cont = emit_sse_tok(r.emitted_tokens[j]);
                            }
                            flush_sse();
                            pending = r.emitted_tokens[r.num_emitted - 1];
                            spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                        } else {
                            engine_.forward_tokens(&pending, 1, true);
                            pending = cg->sample_next(engine_, sp, step_ctr++);
                            capture_stream_logprob(pending);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            cont = emit_sse_tok(pending);
                            flush_sse();
                            spec.observe_m1(step_ms, had_oh);
                        }
                        if (cont && force_tool.due()) {
                            cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                            flush_sse();
                        }
                        if (cont && think.due()) {
                            cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok,
                                                     force_tool.consume_for_think_close());
                            spec.notify_phase_transition();
                            flush_sse();
                        }
                    }
                    if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                    std::string rem = utf8.flush();
                    if (!rem.empty()) {
                        auto [dr, dc] = splitter.feed(rem);
                        if (!dr.empty()) {
                            queue_sse({
                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", cfg_.model_id},
                                {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", dr}}}, {"finish_reason", nullptr}}}}
                            });
                        }
                        if (!dc.empty()) tc_parser.feed(dc, emit_content_delta, emit_tool_delta);
                    }
                    auto [fr, fc] = splitter.finish();
                    if (!fr.empty()) {
                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", fr}}}, {"finish_reason", nullptr}}}}
                        });
                    }
                    if (!fc.empty()) {
                        std::string safe_fc = fc;
                        if (stop_win.active()) stop_win.feed(fc, safe_fc);
                        if (!safe_fc.empty()) tc_parser.feed(safe_fc, emit_content_delta, emit_tool_delta);
                    }
                    if (stop_win.active()) {
                        std::string tail_stop = stop_win.flush();
                        if (!tail_stop.empty()) tc_parser.feed(tail_stop, emit_content_delta, emit_tool_delta);
                    }
                    tc_parser.finish(emit_content_delta, emit_tool_delta);
                    flush_sse();
                    if (tc_parser.emitted_any_tool()) finish_reason = "tool_calls";

                    auto t_end = std::chrono::steady_clock::now();
                    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                    double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                    double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                    write_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"},
                        {"created", created}, {"model", cfg_.model_id},
                        {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", finish_reason}}}},
                        {"usage", make_openai_usage(pids.size(), out_tokens, restored)},
                        {"timings", {
                            {"prompt_ms", prefill_ms},
                            {"visual_ms", visual_ms},
                            {"predicted_ms", decode_ms},
                            {"predicted_per_second", dec_tps},
                            {"prefix_cached_tokens", restored},
                            {"spec_steps", spec.total_spec_steps},
                            {"m1_steps", spec.total_m1_steps},
                            {"avg_accepted", spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0}
                        }}
                    });
                    if (sink.is_writable()) {
                        const std::string done = "data: [DONE]\n\n";
                        sink.write(done.data(), done.size());
                    }
                    sink.done();
                    completed = true;
                    record_request(pids.size(), restored, out_tokens, prefill_ms, decode_ms,
                                   spec.total_spec_steps, spec.total_accepted, spec.total_m1_steps, finish_reason, think.fired, think.used,
                                   rseq, "openai", true);
                    std::fprintf(stderr,
                        "[Req #%llu] in=%zu(hit=%d %s) out=%d dec=%.1f tok/s | prefill=%.0fms | spec=%d m1=%d acc=%.2f | T=%.2f stream=1\n",
                        static_cast<unsigned long long>(rseq), pids.size(), restored,
                        prefix_hit_log_tag(pids.size(), restored).c_str(), out_tokens, dec_tps, prefill_ms,
                        spec.total_spec_steps, spec.total_m1_steps,
                        spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0,
                        double(sp.temperature));
                if (has_visuals) std::fprintf(stderr, "[Req #%llu] visual: decode+embed %.0fms\n", static_cast<unsigned long long>(rseq), visual_ms);
                } catch (const RequestCancelled&) {
                    ++stats_.cancelled;
                    std::fprintf(stderr, "[Req #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
                    sink.done();
                } catch (const std::exception& e) {
                    ++err_count_;
                    std::fprintf(stderr, "[Req #%llu SSE ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                    if (sink.is_writable()) {
                        std::string err_sse = "data: " + nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump() + "\n\ndata: [DONE]\n\n";
                        sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                }
                return completed;
            });
    });

    // =========================================================================
    // OpenAI Text Completions API (POST /v1/completions)
    // Supports raw prompt completions, logprobs/top_logprobs, echo (for exact
    // prompt perplexity evaluation), stop sequences, and SSE streaming.
    // =========================================================================
    svr.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        Hash128 req_tenant_salt{};
        if (lsa_auth_.enabled()) {
            const auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (pol) {
                req_tenant_salt = pol->tenant_salt;
            } else if (cfg_.memory_acl_strict_chat) {
                ++err_count_;
                res.status = 401;
                res.set_content(nlohmann::json{{"error", {{"message", "Unauthorized: valid Bearer token required"}}}}.dump(), "application/json");
                return;
            } else {
                req_tenant_salt = lsa_auth_.unauth_salt();
            }
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        std::vector<int64_t> prompt_ids;
        std::string prompt_text;
        try {
            if (!body.contains("prompt")) {
                throw std::invalid_argument("prompt field required");
            }
            const auto& pr = body["prompt"];
            if (pr.is_string()) {
                prompt_text = pr.get<std::string>();
                prompt_ids = tok_.tokenize_segment(prompt_text, /*allow_special=*/true);
            } else if (pr.is_array() && !pr.empty() && pr[0].is_number_integer()) {
                prompt_ids.reserve(pr.size());
                for (const auto& t : pr) prompt_ids.push_back(t.get<int64_t>());
                prompt_text = tok_.decode(prompt_ids, false);
            } else if (pr.is_array() && pr.size() == 1 && pr[0].is_string()) {
                prompt_text = pr[0].get<std::string>();
                prompt_ids = tok_.tokenize_segment(prompt_text, /*allow_special=*/true);
            } else {
                throw std::invalid_argument("prompt must be a string, single-string array, or integer token array");
            }
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        LogprobRequest lp_req;
        try {
            lp_req = parse_openai_logprobs_request(body, /*is_completions_api=*/true);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        const bool stream = (body.contains("stream") && body["stream"].is_boolean()) ? body["stream"].get<bool>() : false;
        const bool echo   = (body.contains("echo")   && body["echo"].is_boolean())   ? body["echo"].get<bool>()   : false;
        const float temperature = json_float_or(body, "temperature", 0.6f);
        const float top_p = json_float_or(body, "top_p", 0.95f);
        const int top_k = json_int_or(body, "top_k", 64);
        int max_tokens = 256;
        if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            max_tokens = body["max_tokens"].get<int>();
        }
        max_tokens = std::clamp(max_tokens, 0, cfg_.cap_max_tokens);
        const bool has_explicit_seed = body.contains("seed") && body["seed"].is_number_integer();
        uint64_t seed = has_explicit_seed
            ? static_cast<uint64_t>(body["seed"].get<int64_t>())
            : static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());

        std::vector<std::string> stops;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto& s : body["stop"]) if (s.is_string()) stops.push_back(s.get<std::string>());
            }
        }

        const int max_ctx = effective_max_ctx();
        if (prompt_ids.empty()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "prompt tokenized to empty sequence"}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {
                {"message", "Prompt length exceeds model maximum context (" + std::to_string(max_ctx) + ")"},
                {"type", "invalid_request_error"}, {"param", "prompt"}, {"code", "context_length_exceeded"}
            }}}.dump(), "application/json");
            return;
        }
        max_tokens = std::min(max_tokens, std::max(0, max_ctx - static_cast<int>(prompt_ids.size())));

        const uint64_t rseq = ++req_count_;
        const std::string req_id = "cmpl-hf-" + std::to_string(rseq);
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        if (!stream) {
            ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
            BusyGuard bg(busy_);
            try {
                (void)cudaSetDevice(cfg_.device_id);
                auto t_start = std::chrono::steady_clock::now();
                LiveTelemetry::ActiveGuard tguard(telemetry_);
                telemetry_.begin_prefill(rseq, false, prompt_ids.size());
                CancelScope cancel(engine_, [&req] { return req.is_connection_closed(); });

                int restored = 0;
                std::vector<TokenLogprobEntry> all_lps;
                std::vector<bool> all_has_lp;
                std::vector<float> lp_logits_buf;

                if (echo && lp_req.enabled) {
                    engine_.reset_state();
                    std::vector<float> prompt_lps;
                    engine_.eval_sequence_logprobs(
                        prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                        prompt_lps, &lp_logits_buf, /*start_pos=*/0);
                    all_lps.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens));
                    all_has_lp.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens));
                    for (size_t i = 0; i < prompt_ids.size(); ++i) {
                        TokenLogprobEntry e;
                        e.token_id = prompt_ids[i];
                        if (i == 0) {
                            all_has_lp.push_back(false);
                        } else {
                            e.logprob = prompt_lps[i - 1];
                            all_has_lp.push_back(true);
                        }
                        all_lps.push_back(std::move(e));
                    }
                } else {
                    restored = engine_.prefill_with_prefix_cache(
                        prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                        /*compute_logits=*/true, /*save_imprints=*/true, /*use_prefix_cache=*/true,
                        /*pinned_prefix=*/0, req_tenant_salt);
                }
                telemetry_.mark_prefill_done(restored > 0 ? static_cast<size_t>(restored) : 0, 0);
                auto t_prefill = std::chrono::steady_clock::now();

                SamplingParams sp{};
                sp.temperature = temperature;
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.seed = seed;

                Utf8StreamDecoder utf8;
                std::string acc_text = echo ? prompt_text : std::string{};
                std::string gen_text;
                std::string finish_reason = (max_tokens == 0) ? "stop" : "length";
                int out_tokens = 0;
                std::vector<int64_t> gen_ids;
                uint64_t step_ctr = 0;

                auto emit_comp_tok = [&](int64_t tok_id) -> bool {
                    if (req.is_connection_closed()) { finish_reason = "stop"; return false; }
                    ++out_tokens;
                    telemetry_.add_output_tokens(1);
                    if (tok_.is_stop_token(tok_id)) { finish_reason = "stop"; return false; }
                    gen_ids.push_back(tok_id);
                    if (lp_req.enabled) {
                        engine_.copy_last_logits_to_host(lp_logits_buf);
                        all_lps.push_back(compute_token_logprob_from_logits(
                            lp_logits_buf.data(), ModelConfig::VOCAB_SIZE, tok_id, lp_req.top_logprobs));
                        all_has_lp.push_back(true);
                    }
                    std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                    gen_text += piece;
                    size_t cut = std::string::npos;
                    if (!stops.empty() && has_stop_match(gen_text, stops, cut)) {
                        gen_text.resize(cut);
                        finish_reason = "stop";
                        return false;
                    }
                    if (hf::has_token_repeat_loop(gen_ids)) {
                        finish_reason = "stop";
                        return false;
                    }
                    return out_tokens < max_tokens;
                };

                if (max_tokens > 0) {
                    int64_t pending = engine_.sample_token_gpu(sp, step_ctr++);
                    bool cont = emit_comp_tok(pending);
                    while (cont) {
                        if (engine_.seq_len() + 1 > max_ctx) {
                            finish_reason = "length";
                            break;
                        }
                        engine_.forward_tokens(&pending, 1, true);
                        pending = engine_.sample_token_gpu(sp, step_ctr++);
                        cont = emit_comp_tok(pending);
                    }
                }
                gen_text += utf8.flush();
                acc_text += gen_text;

                auto t_end = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                nlohmann::json choice0 = {
                    {"text", acc_text},
                    {"index", 0},
                    {"logprobs", nullptr},
                    {"finish_reason", finish_reason}
                };
                if (lp_req.enabled) {
                    choice0["logprobs"] = format_completions_logprobs_json(
                        all_lps, all_has_lp,
                        [&](int64_t id) { return tok_.decode_one(id, false); },
                        /*include_top_map=*/true);
                }

                nlohmann::json resp = {
                    {"id", req_id},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", cfg_.model_id},
                    {"choices", nlohmann::json::array({std::move(choice0)})},
                    {"usage", make_openai_usage(prompt_ids.size(), out_tokens, restored)},
                    {"timings", {
                        {"prompt_ms", prefill_ms},
                        {"prompt_per_second", prompt_ids.size() * 1000.0 / std::max(prefill_ms, 0.001)},
                        {"predicted_ms", decode_ms},
                        {"predicted_per_second", dec_tps},
                        {"prefix_cached_tokens", restored}
                    }}
                };
                res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                record_request(prompt_ids.size(), restored, out_tokens, prefill_ms, decode_ms,
                               0, 0, out_tokens, finish_reason, false, 0, rseq, "openai", false);
            } catch (const RequestCancelled&) {
                ++stats_.cancelled;
            } catch (const std::exception& e) {
                ++err_count_;
                res.status = 500;
                res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump(), "application/json");
            }
            return;
        }

        auto sp_prompt = std::make_shared<std::vector<int64_t>>(std::move(prompt_ids));
        auto sp_stops  = std::make_shared<std::vector<std::string>>(std::move(stops));
        res.set_chunked_content_provider("text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) {
                ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
                BusyGuard bg(busy_);
                bool completed = false;
                try {
                    (void)cudaSetDevice(cfg_.device_id);
                    const auto& pids = *sp_prompt;
                    const auto& stop_list = *sp_stops;
                    auto t_start = std::chrono::steady_clock::now();
                    LiveTelemetry::ActiveGuard tguard(telemetry_);
                    telemetry_.begin_prefill(rseq, false, pids.size());
                    CancelScope cancel(engine_, [&sink] { return !sink.is_writable(); });

                    const int restored = engine_.prefill_with_prefix_cache(
                        pids.data(), static_cast<int>(pids.size()),
                        /*compute_logits=*/true, /*save_imprints=*/true, /*use_prefix_cache=*/true,
                        /*pinned_prefix=*/0, req_tenant_salt);
                    telemetry_.mark_prefill_done(restored > 0 ? static_cast<size_t>(restored) : 0, 0);
                    auto t_prefill = std::chrono::steady_clock::now();

                    auto write_sse = [&](const nlohmann::json& chunk) {
                        if (!sink.is_writable()) return;
                        std::string s = "data: " + chunk.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
                        sink.write(s.data(), s.size());
                    };

                    if (echo && !prompt_text.empty()) {
                        write_sse({
                            {"id", req_id}, {"object", "text_completion"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"text", prompt_text}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", nullptr}}}}
                        });
                    }

                    SamplingParams sp{};
                    sp.temperature = temperature;
                    sp.top_p = top_p;
                    sp.top_k = top_k;
                    sp.seed = seed;

                    Utf8StreamDecoder utf8;
                    StreamingStopWindow stop_win(stop_list);
                    std::string finish_reason = (max_tokens == 0) ? "stop" : "length";
                    int out_tokens = 0;
                    std::vector<int64_t> gen_ids;
                    std::vector<float> lp_logits_buf;
                    uint64_t step_ctr = 0;

                    auto emit_stream_comp = [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) { finish_reason = "stop"; return false; }
                        ++out_tokens;
                        telemetry_.add_output_tokens(1);
                        if (tok_.is_stop_token(tok_id)) { finish_reason = "stop"; return false; }
                        gen_ids.push_back(tok_id);
                        nlohmann::json lp_json = nullptr;
                        if (lp_req.enabled) {
                            engine_.copy_last_logits_to_host(lp_logits_buf);
                            TokenLogprobEntry e = compute_token_logprob_from_logits(
                                lp_logits_buf.data(), ModelConfig::VOCAB_SIZE, tok_id, lp_req.top_logprobs);
                            lp_json = format_completions_logprobs_json(
                                {e}, {true}, [&](int64_t id) { return tok_.decode_one(id, false); }, true);
                        }
                        std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                        if (!piece.empty() || lp_req.enabled) {
                            std::string safe_p = piece;
                            bool hit_stop = !piece.empty() && stop_win.active() && stop_win.feed(piece, safe_p);
                            if (!safe_p.empty() || lp_req.enabled) {
                                write_sse({
                                    {"id", req_id}, {"object", "text_completion"},
                                    {"created", created}, {"model", cfg_.model_id},
                                    {"choices", {{{"text", safe_p}, {"index", 0}, {"logprobs", lp_json}, {"finish_reason", nullptr}}}}
                                });
                            }
                            if (hit_stop) { finish_reason = "stop"; return false; }
                        }
                        if (hf::has_token_repeat_loop(gen_ids)) { finish_reason = "stop"; return false; }
                        return out_tokens < max_tokens;
                    };

                    if (max_tokens > 0) {
                        int64_t pending = engine_.sample_token_gpu(sp, step_ctr++);
                        bool cont = emit_stream_comp(pending);
                        while (cont && sink.is_writable()) {
                            if (engine_.seq_len() + 1 > max_ctx) { finish_reason = "length"; break; }
                            engine_.forward_tokens(&pending, 1, true);
                            pending = engine_.sample_token_gpu(sp, step_ctr++);
                            cont = emit_stream_comp(pending);
                        }
                    }
                    std::string tail = utf8.flush();
                    if (stop_win.active()) tail += stop_win.flush();
                    if (!tail.empty()) {
                        write_sse({
                            {"id", req_id}, {"object", "text_completion"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"text", tail}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", nullptr}}}}
                        });
                    }
                    auto t_end = std::chrono::steady_clock::now();
                    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                    double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                    write_sse({
                        {"id", req_id}, {"object", "text_completion"},
                        {"created", created}, {"model", cfg_.model_id},
                        {"choices", {{{"text", ""}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", finish_reason}}}},
                        {"usage", make_openai_usage(pids.size(), out_tokens, restored)}
                    });
                    if (sink.is_writable()) {
                        const std::string done = "data: [DONE]\n\n";
                        sink.write(done.data(), done.size());
                    }
                    sink.done();
                    completed = true;
                    record_request(pids.size(), restored, out_tokens, prefill_ms, decode_ms,
                                   0, 0, out_tokens, finish_reason, false, 0, rseq, "openai", true);
                } catch (const RequestCancelled&) {
                    ++stats_.cancelled;
                    sink.done();
                } catch (const std::exception& e) {
                    ++err_count_;
                    if (sink.is_writable()) {
                        std::string err_sse = "data: " + nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump() + "\n\ndata: [DONE]\n\n";
                        sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                }
                return completed;
            });
    });

    // =========================================================================
    // Native Anthropic Messages API (POST /v1/messages/count_tokens & /v1/messages)
    // Enables direct zero-proxy connection from Claude Code & Claude Desktop!
    // =========================================================================
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
            nlohmann::json o_msgs, o_tools;
            convert_anthropic_to_openai(body, o_msgs, o_tools);
            ToolChoiceSpec tc = parse_tool_choice(body, o_tools, /*is_anthropic=*/true);
            apply_tool_choice_to_tools(tc, o_tools);
            ChatEncodeOptions copts = parse_anthropic_think_opts(body);
            auto pids = chat_.render_tokens(o_msgs, o_tools, copts);
            res.set_content(nlohmann::json{{"input_tokens", pids.size()}}.dump(), "application/json");
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }.dump(), "application/json");
        }
    });

    svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        Hash128 req_tenant_salt{};
        if (lsa_auth_.enabled()) {
            const auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (pol) {
                req_tenant_salt = pol->tenant_salt;
            } else if (cfg_.memory_acl_strict_chat) {
                ++err_count_;
                res.status = 401;
                res.set_content(nlohmann::json{{"type", "error"}, {"error", {{"type", "authentication_error"}, {"message", "Unauthorized"}}}}.dump(), "application/json");
                return;
            } else {
                req_tenant_salt = lsa_auth_.unauth_salt();
            }
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }.dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", "messages array required"}}}
            }.dump(), "application/json");
            return;
        }

        const bool stream = (body.contains("stream") && body["stream"].is_boolean()) ? body["stream"].get<bool>() : false;
        const float temperature = json_float_or(body, "temperature", 0.6f);
        const float top_p = json_float_or(body, "top_p", 0.95f);
        const int top_k = json_int_or(body, "top_k", 64);
        int max_tokens = cfg_.default_max_tokens;
        if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            max_tokens = body["max_tokens"].get<int>();
        }
        max_tokens = std::clamp(max_tokens, 1, cfg_.cap_max_tokens);
        const int client_think = client_think_budget(body);
        const std::string req_model = body.value("model", cfg_.model_id);
        const bool has_explicit_seed = body.contains("seed") && body["seed"].is_number_integer();
        const uint64_t seed = parse_request_seed(
            body, static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));

        std::vector<std::string> stops;
        if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
            for (const auto& s : body["stop_sequences"]) {
                if (s.is_string() && !s.get<std::string>().empty()) stops.push_back(s.get<std::string>());
            }
        }

        nlohmann::json o_msgs, tools;
        ChatEncodeOptions copts = parse_anthropic_think_opts(body);
        const bool allow_parallel = parse_allow_parallel_tool_calls(body, /*is_anthropic=*/true);
        const int max_tools_cap = allow_parallel ? 0 : 1;
        std::vector<int64_t> prompt_ids;
        bool start_in_think = false;
        ToolChoiceSpec tool_choice;
        std::vector<int64_t> forced_tool_ids;
        std::string forced_tool_text;
        bool prefill_forced_tool = false;
        auto cg = std::make_shared<ConstrainedDecoding>();
        std::vector<float> visual_rows;
        std::vector<VisualGrid> visual_grids;
        nlohmann::json render_msgs;
        bool has_visuals = false;
        double visual_ms = 0.0; // decode + vision-tower time of this request
        try {
            convert_anthropic_to_openai(body, o_msgs, tools);
            preserve_anthropic_tool_input_order(req.body, o_msgs);
            render_msgs = o_msgs;
            if (count_visual_blocks(o_msgs) > 0) {
                if (!vision_ || !vision_->loaded()) throw VisionUnavailable{};
                const auto tv0 = std::chrono::steady_clock::now();
                has_visuals = prepare_visuals(o_msgs, render_msgs, visual_rows, visual_grids);
                visual_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            }
            tool_choice = parse_tool_choice(body, tools, /*is_anthropic=*/true);
            apply_tool_choice_to_tools(tool_choice, tools);
            std::string eff = Qwen4ChatEncoder::normalize_thinking_controls(copts.enable_thinking, copts.reasoning_effort);
            start_in_think = (eff != "off");
            cg->configure(tok_, body, tools, tool_choice, start_in_think);
            prompt_ids = chat_.render_tokens(render_msgs, tools, copts);
            if (tool_choice.forces_tool()) {
                forced_tool_text = tool_choice.forced_prefix();
                for (const auto& seg : tool_choice.forced_segments()) {
                    auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
                    forced_tool_ids.insert(forced_tool_ids.end(), piece.begin(), piece.end());
                }
                if (!start_in_think && !forced_tool_ids.empty()) {
                    prompt_ids.insert(prompt_ids.end(), forced_tool_ids.begin(), forced_tool_ids.end());
                    prefill_forced_tool = true;
                }
            }
        } catch (const VisionUnavailable&) {
            ++err_count_;
            res.status = 400;
            respond_invalid_visual(res, "image/video input is not available: the vision tower is not loaded "
                                        "on this server (start without --no-vision and with a multimodal model)",
                                   "vision_unavailable", /*is_anthropic=*/true);
            return;
        } catch (const VisualSourceError& e) {
            ++err_count_;
            std::fprintf(stderr, "[Vision] rejected visual input: %s\n", e.what());
            res.status = 400;
            respond_invalid_visual(res, e.client_message(), "invalid_image", /*is_anthropic=*/true);
            return;
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }.dump(), "application/json");
            return;
        }

        const int max_ctx = effective_max_ctx();
        if (prompt_ids.empty() || static_cast<int>(prompt_ids.size()) >= max_ctx) {
            ++err_count_;
            res.status = 400;
            std::string msg = prompt_ids.empty()
                ? "Rendered prompt is empty"
                : ("prompt is too long: " + std::to_string(prompt_ids.size()) + " tokens > " + std::to_string(max_ctx) + " maximum");
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", msg}}}
            }.dump(), "application/json");
            return;
        }
        const int rem_ctx = max_ctx - static_cast<int>(prompt_ids.size());
        max_tokens = std::min(max_tokens, std::max(1, rem_ctx));

        const uint64_t rseq = ++req_count_;
        const std::string msg_id = make_anthropic_msg_id(rseq);
        const std::string call_prefix = "toolu_hf_" + std::to_string(rseq) + "_";

        if (!stream) {
            ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
            BusyGuard bg(busy_);
            try {
                auto t_start = std::chrono::steady_clock::now();
                LiveTelemetry::ActiveGuard tguard(telemetry_);
                telemetry_.begin_prefill(rseq, true, prompt_ids.size());
                VisualOverrideGuard vguard(engine_);
                if (has_visuals && !visual_rows.empty()) {
                    vguard.arm(); // from here every exit path clears both engine overrides
                    apply_visual_override(prompt_ids, visual_rows, visual_grids);
                }
                CancelScope cancel(engine_, [&req] { return req.is_connection_closed(); });
                GuestScope guest(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                 static_cast<int>(prompt_ids.size()) + max_tokens + 16, req_tenant_salt);
                update_prefix_first_diff(last_prompt_tokens_, last_prompt_tenant_salt_, last_prefix_first_diff_,
                                         tok_, prompt_ids, req_tenant_salt);
                if (engine_.has_photon() && hf::atomic_tool_schema_enabled() && prompt_ids.size() >= 4096) {
                    engine_.set_next_pinned_exact_ranges(
                        hf::build_atomic_tool_pin_ranges_from_tokens(
                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            [&](int64_t id) { return tok_.decode_one(id, false); },
                            std::max(512, engine_.config().photon_front_exact)));
                }
                if (engine_.has_photon() && engine_.config().photon_entropy_gate &&
                    hf::photon_entropy_gate_env_enabled() &&
                    prompt_ids.size() >= static_cast<size_t>(engine_.config().photon_threshold)) {
                    engine_.set_next_photon_structural_ratios(
                        hf::photon_classify_structural_from_tokens(
                            prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            [&](int64_t id) { return tok_.decode_one(id, false); }));
                }
                const int restored = engine_.prefill_with_prefix_cache(
                    prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                    /*compute_logits=*/true, /*save_imprints=*/!has_visuals,
                    /*use_prefix_cache=*/!has_visuals,
                    static_cast<int>(chat_.system_prefix_len(prompt_ids.data(), prompt_ids.size())),
                    req_tenant_salt);
                vguard.clear();
                telemetry_.mark_prefill_done(restored > 0 ? static_cast<size_t>(restored) : 0, 0);

                auto think = ThinkBudget::make(start_in_think, cfg_.think_budget, client_think, max_tokens, tok_);
                auto force_tool = ToolChoiceForce::make(start_in_think, forced_tool_ids, tok_);
                ThinkSplit splitter(start_in_think);
                Utf8StreamDecoder utf8;
                std::string acc_reasoning, acc_content, acc_raw;
                if (prefill_forced_tool) acc_content = forced_tool_text;

                std::string stop_reason = "max_tokens";
                int out_tokens = 0;
                std::vector<int64_t> gen_ids;

                SamplingParams sp{};
                sp.temperature = temperature;
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.seed = seed;

                auto emit_token = [&](int64_t tok_id) -> bool {
                    if (req.is_connection_closed()) { stop_reason = "end_turn"; return false; }
                    ++out_tokens;
                    telemetry_.add_output_tokens(1);
                    think.observe(tok_id);
                    cg->observe(tok_id);
                    force_tool.observe(tok_id);
                    if (tok_.is_stop_token(tok_id)) {
                        stop_reason = "end_turn";
                        return false;
                    }
                    gen_ids.push_back(tok_id);
                    std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                    auto [dr, dc] = splitter.feed(piece);
                    acc_reasoning += dr;
                    acc_content += dc;
                    size_t cut = std::string::npos;
                    if (!stops.empty() && has_stop_match(acc_content, stops, cut)) {
                        acc_content.resize(cut);
                        stop_reason = "stop_sequence";
                        return false;
                    }
                    if (hf::has_token_repeat_loop(gen_ids)) {
                        if (think.trigger_loop_exit()) return out_tokens < max_tokens;
                        stop_reason = "end_turn";
                        return false;
                    }
                    return out_tokens < max_tokens;
                };

                int64_t first_id = cg->sample_next(engine_, sp, 0);
                auto t_prefill = std::chrono::steady_clock::now();
                bool cont = emit_token(first_id);
                uint64_t step_ctr = 1;
                int64_t pending = first_id;
                if (cont && force_tool.due()) {
                    cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                }

                AdaptiveSpecController spec;
                const int spec_bucket = AdaptiveSpecController::context_bucket(prompt_ids.size());
                spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                          static_cast<int>(prompt_ids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                const bool gaad_lite_on = gaad_lite_enabled();
                GaaDLiteDrafter gaad_drafter = make_gaad_drafter(tok_, tools, tool_choice, gaad_lite_on);
                while (cont) {
                    if (engine_.seq_len() + 1 > max_ctx) { stop_reason = "max_tokens"; break; }
                    auto ts0 = std::chrono::steady_clock::now();
                    const int spec_room = engine_.speculative_room(max_ctx, pending);
                    const int gaad_room = max_ctx - engine_.seq_len() - 1;
                    const int64_t gaad_pos = engine_.seq_len();
                    std::vector<int64_t> gaad_draft;
                    if (gaad_lite_on && !cg->active() && gaad_room >= 1) {
                        gaad_draft = gaad_drafter.draft(acc_content,
                            std::min(gaad_room, GaaDLiteDrafter::kMaxDraftTokens), gaad_pos);
                    }
                    const int64_t spec_stop = gaad_lite_on ? force_tool.stop_token() : -1;
                    const bool can_spec = (gaad_lite_on || !force_tool.active()) && !cg->active() &&
                                          (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                    if (!gaad_draft.empty()) {
                        auto r = engine_.decode_step_speculative_external(pending, gaad_draft.data(),
                            static_cast<int>(gaad_draft.size()), sp, step_ctr++, spec_stop);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        for (int j = 0; j < r.num_emitted && cont; ++j) cont = emit_token(r.emitted_tokens[j]);
                        pending = r.emitted_tokens[r.num_emitted - 1];
                        gaad_drafter.observe(gaad_pos, r.num_accepted_drafts);
                        spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                    } else if (can_spec) {
                        const int k_req = std::min(spec.cur_k, spec_room);
                        auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++, spec_stop);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        for (int j = 0; j < r.num_emitted && cont; ++j) cont = emit_token(r.emitted_tokens[j]);
                        pending = r.emitted_tokens[r.num_emitted - 1];
                        if (r.skipped_to_m1) spec.observe_m1(step_ms, had_oh);
                        else                 spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                    } else {
                        engine_.forward_tokens(&pending, 1, true);
                        pending = cg->sample_next(engine_, sp, step_ctr++);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        cont = emit_token(pending);
                        spec.observe_m1(step_ms, had_oh);
                    }
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                    }
                    if (cont && think.due()) {
                        cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_token,
                                                 force_tool.consume_for_think_close());
                        spec.notify_phase_transition();
                    }
                }
                if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                std::string rem = utf8.flush();
                if (!rem.empty()) {
                    auto [dr, dc] = splitter.feed(rem);
                    acc_reasoning += dr; acc_content += dc;
                }
                auto [fr, fc] = splitter.finish();
                acc_reasoning += fr; acc_content += fc;

                std::string clean_content;
                nlohmann::json tool_calls;
                parse_tool_calls_if_enabled(acc_content, clean_content, tool_calls, tools, call_prefix);
                enforce_tool_call_cap(tool_calls, allow_parallel);

                nlohmann::json content_blocks = nlohmann::json::array();
                if (!acc_reasoning.empty()) {
                    content_blocks.push_back({{"type", "thinking"}, {"thinking", acc_reasoning}, {"signature", "hf-local"}});
                }
                if (!clean_content.empty()) {
                    content_blocks.push_back({{"type", "text"}, {"text", clean_content}});
                }
                if (tool_calls.is_array() && !tool_calls.empty()) {
                    stop_reason = "tool_use";
                    for (const auto& tc : tool_calls) {
                        const auto& fn = tc["function"];
                        nlohmann::json input_obj = nlohmann::json::object();
                        try {
                            auto parsed_in = nlohmann::json::parse(fn["arguments"].get<std::string>());
                            if (parsed_in.is_object()) input_obj = std::move(parsed_in);
                        } catch (...) {}
                        content_blocks.push_back({
                            {"type", "tool_use"},
                            {"id", tc["id"]},
                            {"name", fn["name"]},
                            {"input", std::move(input_obj)}
                        });
                    }
                }
                if (content_blocks.empty()) {
                    content_blocks.push_back({{"type", "text"}, {"text", ""}});
                }

                auto t_end = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                const size_t uncached_in = (prompt_ids.size() > static_cast<size_t>(restored))
                    ? (prompt_ids.size() - static_cast<size_t>(restored)) : 0;
                nlohmann::json resp = {
                    {"id", msg_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"model", req_model},
                    {"content", std::move(content_blocks)},
                    {"stop_reason", stop_reason},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"input_tokens", uncached_in},
                        {"cache_creation_input_tokens", 0},
                        {"cache_read_input_tokens", restored},
                        {"output_tokens", out_tokens}
                    }}
                };
                const int pfd = last_prefix_first_diff_.load(std::memory_order_relaxed);
                res.set_header("X-Nefon-Prefix-First-Diff", std::to_string(pfd));
                http_common::set_nefon_telemetry_headers(
                    res, restored > 0 ? static_cast<size_t>(restored) : 0,
                    restored > 0 ? "hit" : ("mismatch_at_" + std::to_string(pfd)),
                    static_cast<uint64_t>(spec.total_accepted), static_cast<uint64_t>(spec.total_spec_steps));
                set_prefix_hit_extra_headers(res, prompt_ids.size(), restored);
                res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                record_request(prompt_ids.size(), restored, out_tokens, prefill_ms, decode_ms,
                               spec.total_spec_steps, spec.total_accepted, spec.total_m1_steps, stop_reason, think.fired, think.used,
                               rseq, "anthropic", false);
                std::fprintf(stderr,
                    "[Anthropic #%llu] in=%zu(hit=%d %s) out=%d dec=%.1f tok/s | prefill=%.0fms | stop=%s stream=0%s\n",
                    static_cast<unsigned long long>(rseq), prompt_ids.size(), restored,
                    prefix_hit_log_tag(prompt_ids.size(), restored).c_str(), out_tokens, dec_tps, prefill_ms, stop_reason.c_str(), visual_ms_tag(has_visuals, visual_ms).c_str());
            if (has_visuals) std::fprintf(stderr, "[Anthropic #%llu] visual: decode+embed %.0fms\n", static_cast<unsigned long long>(rseq), visual_ms);
            } catch (const RequestCancelled&) {
                ++stats_.cancelled;
                std::fprintf(stderr, "[Anthropic #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
            } catch (const std::exception& e) {
                ++err_count_;
                res.status = 500;
                res.set_content(nlohmann::json{
                    {"type", "error"},
                    {"error", {{"type", "api_error"}, {"message", e.what()}}}
                }.dump(), "application/json");
            }
            return;
        }

        // Anthropic Messages API Streaming SSE
        auto sp_prompt = std::make_shared<std::vector<int64_t>>(std::move(prompt_ids));
        auto sp_tools  = std::make_shared<nlohmann::json>(std::move(tools));
        auto sp_stops  = std::make_shared<std::vector<std::string>>(std::move(stops));
        auto sp_forced_ids = std::make_shared<std::vector<int64_t>>(std::move(forced_tool_ids));
        auto sp_visual_rows = std::make_shared<std::vector<float>>(std::move(visual_rows));
        auto sp_visual_grids = std::make_shared<std::vector<VisualGrid>>(std::move(visual_grids));
        const bool has_visuals_stream = has_visuals;
        res.set_chunked_content_provider("text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) {
                ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
                BusyGuard bg(busy_);
                // A chunked provider that returns false makes httplib treat the response as
                // cancelled and drop the keep-alive connection after the last byte. Only a
                // cancelled or failed stream does that; a completed one returns true.
                bool completed = false;
                try {
                    const auto& pids = *sp_prompt;
                    const auto& tdefs = *sp_tools;
                    const auto& stop_list = *sp_stops;

                    auto think = ThinkBudget::make(start_in_think, cfg_.think_budget, client_think, max_tokens, tok_);
                    auto force_tool = ToolChoiceForce::make(start_in_think, *sp_forced_ids, tok_);
                    ThinkSplit splitter(start_in_think);
                    Utf8StreamDecoder utf8;
                    std::string stop_reason = "max_tokens";
                    int out_tokens = 0;
                    StreamingStopWindow stop_win(stop_list);
                    ToolCallStreamParser tc_parser(tdefs, call_prefix, tdefs.is_array() && !tdefs.empty(), max_tools_cap);
                    auto steady_now_ms = []() -> int64_t {
                        return std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                    };
                    SseKeepAlive keep_alive(steady_now_ms(), 2000);

                    std::string sse_buf;
                    sse_buf.reserve(4096);
                    auto queue_ev = [&](const char* ev_name, const nlohmann::json& payload) {
                        sse_buf += "event: ";
                        sse_buf += ev_name;
                        sse_buf += "\ndata: ";
                        sse_buf += payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                        sse_buf += "\n\n";
                    };
                    auto flush_ev = [&]() {
                        if (!sink.is_writable()) return;
                        const int64_t now_ms = steady_now_ms();
                        if (!sse_buf.empty()) {
                            sink.write(sse_buf.data(), sse_buf.size());
                            sse_buf.clear();
                            keep_alive.mark_emitted(now_ms);
                        } else if (keep_alive.due(now_ms, tc_parser.is_buffering())) {
                            const char* ping = SseKeepAlive::anthropic_ping_frame();
                            sink.write(ping, std::char_traits<char>::length(ping));
                            keep_alive.mark_emitted(now_ms);
                        }
                    };

                    auto t_start = std::chrono::steady_clock::now();
                    LiveTelemetry::ActiveGuard tguard(telemetry_);
                    telemetry_.begin_prefill(rseq, true, pids.size());
                    VisualOverrideGuard vguard(engine_);
                    if (has_visuals_stream && !sp_visual_rows->empty()) {
                        vguard.arm(); // from here every exit path clears both engine overrides
                        apply_visual_override(pids, *sp_visual_rows, *sp_visual_grids);
                    }
                    CancelScope cancel(engine_, [&sink] { return !sink.is_writable(); });
                    GuestScope guest(engine_, pids.data(), static_cast<int>(pids.size()),
                                     static_cast<int>(pids.size()) + max_tokens + 16, req_tenant_salt);
                    update_prefix_first_diff(last_prompt_tokens_, last_prompt_tenant_salt_, last_prefix_first_diff_,
                                             tok_, pids, req_tenant_salt);
                    if (engine_.has_photon() && hf::atomic_tool_schema_enabled() && pids.size() >= 4096) {
                        engine_.set_next_pinned_exact_ranges(
                            hf::build_atomic_tool_pin_ranges_from_tokens(
                                pids.data(), static_cast<int>(pids.size()),
                                [&](int64_t id) { return tok_.decode_one(id, false); },
                                std::max(512, engine_.config().photon_front_exact)));
                    }
                    if (engine_.has_photon() && engine_.config().photon_entropy_gate &&
                        hf::photon_entropy_gate_env_enabled() &&
                        pids.size() >= static_cast<size_t>(engine_.config().photon_threshold)) {
                        engine_.set_next_photon_structural_ratios(
                            hf::photon_classify_structural_from_tokens(
                                pids.data(), static_cast<int>(pids.size()),
                                [&](int64_t id) { return tok_.decode_one(id, false); }));
                    }
                    const int restored = engine_.prefill_with_prefix_cache(
                        pids.data(), static_cast<int>(pids.size()),
                        /*compute_logits=*/true, /*save_imprints=*/!has_visuals_stream,
                        /*use_prefix_cache=*/!has_visuals_stream,
                        static_cast<int>(chat_.system_prefix_len(pids.data(), pids.size())),
                        req_tenant_salt);
                    vguard.clear();
                    telemetry_.mark_prefill_done(restored > 0 ? static_cast<size_t>(restored) : 0, 0);
                    auto t_prefill = std::chrono::steady_clock::now();

                    const size_t uncached_in = (pids.size() > static_cast<size_t>(restored))
                        ? (pids.size() - static_cast<size_t>(restored)) : 0;
                    queue_ev("message_start", {
                        {"type", "message_start"},
                        {"message", {
                            {"id", msg_id},
                            {"type", "message"},
                            {"role", "assistant"},
                            {"model", req_model},
                            {"content", nlohmann::json::array()},
                            {"stop_reason", nullptr},
                            {"stop_sequence", nullptr},
                            {"usage", {
                                {"input_tokens", uncached_in},
                                {"cache_creation_input_tokens", 0},
                                {"cache_read_input_tokens", restored},
                                {"output_tokens", 0}
                            }}
                        }}
                    });

                    enum class BlkType { None, Thinking, Text };
                    BlkType cur_blk = BlkType::None;
                    int cur_blk_idx = -1;
                    int next_blk_idx = 0;

                    auto close_open_blk = [&]() {
                        if (cur_blk == BlkType::Thinking) {
                            queue_ev("content_block_delta", {
                                {"type", "content_block_delta"},
                                {"index", cur_blk_idx},
                                {"delta", {{"type", "signature_delta"}, {"signature", "hf-local"}}}
                            });
                            queue_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", cur_blk_idx}});
                        } else if (cur_blk == BlkType::Text) {
                            queue_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", cur_blk_idx}});
                        }
                        cur_blk = BlkType::None;
                    };
                    auto emit_think_delta = [&](const std::string& dr) {
                        if (dr.empty()) return;
                        if (cur_blk != BlkType::Thinking) {
                            close_open_blk();
                            cur_blk_idx = next_blk_idx++;
                            cur_blk = BlkType::Thinking;
                            queue_ev("content_block_start", {
                                {"type", "content_block_start"},
                                {"index", cur_blk_idx},
                                {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                            });
                        }
                        queue_ev("content_block_delta", {
                            {"type", "content_block_delta"},
                            {"index", cur_blk_idx},
                            {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}
                        });
                    };
                    auto emit_text_delta = [&](const std::string& txt) {
                        if (txt.empty()) return;
                        if (cur_blk != BlkType::Text) {
                            close_open_blk();
                            cur_blk_idx = next_blk_idx++;
                            cur_blk = BlkType::Text;
                            queue_ev("content_block_start", {
                                {"type", "content_block_start"},
                                {"index", cur_blk_idx},
                                {"content_block", {{"type", "text"}, {"text", ""}}}
                            });
                        }
                        queue_ev("content_block_delta", {
                            {"type", "content_block_delta"},
                            {"index", cur_blk_idx},
                            {"delta", {{"type", "text_delta"}, {"text", txt}}}
                        });
                    };
                    auto emit_tool_block = [&](const nlohmann::json& tc) {
                        close_open_blk();
                        const int tidx = next_blk_idx++;
                        const auto& fn = tc["function"];
                        const std::string args_str = fn["arguments"].is_string()
                            ? fn["arguments"].get<std::string>() : fn["arguments"].dump();
                        queue_ev("content_block_start", {
                            {"type", "content_block_start"},
                            {"index", tidx},
                            {"content_block", {
                                {"type", "tool_use"},
                                {"id", tc["id"]},
                                {"name", fn["name"]},
                                {"input", nlohmann::json::object()}
                            }}
                        });
                        if (!args_str.empty()) {
                            queue_ev("content_block_delta", {
                                {"type", "content_block_delta"},
                                {"index", tidx},
                                {"delta", {{"type", "input_json_delta"}, {"partial_json", args_str}}}
                            });
                        }
                        queue_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", tidx}});
                    };

                    if (prefill_forced_tool) {
                        tc_parser.feed(forced_tool_text, emit_text_delta, emit_tool_block);
                    }
                    std::string gaad_content = prefill_forced_tool ? forced_tool_text : std::string{};
                    const bool gaad_lite_on = gaad_lite_enabled();
                    GaaDLiteDrafter gaad_drafter = make_gaad_drafter(tok_, tdefs, tool_choice, gaad_lite_on);

                    SamplingParams sp{};
                    sp.temperature = temperature;
                    sp.top_p = top_p;
                    sp.top_k = top_k;
                    sp.seed = seed;

                    std::vector<int64_t> gen_ids;
                    auto emit_sse_tok = [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) { stop_reason = "end_turn"; return false; }
                        ++out_tokens;
                        telemetry_.add_output_tokens(1);
                        think.observe(tok_id);
                        cg->observe(tok_id);
                        force_tool.observe(tok_id);
                        if (tok_.is_stop_token(tok_id)) { stop_reason = "end_turn"; return false; }
                        gen_ids.push_back(tok_id);
                        std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                        if (!piece.empty()) {
                            auto [dr, dc] = splitter.feed(piece);
                            gaad_content += dc;
                            if (!dr.empty()) emit_think_delta(dr);
                            if (!dc.empty()) {
                                std::string safe_dc = dc;
                                bool hit_stop = stop_win.active() && stop_win.feed(dc, safe_dc);
                                if (!safe_dc.empty()) {
                                    tc_parser.feed(safe_dc, emit_text_delta, emit_tool_block);
                                }
                                if (hit_stop) {
                                    stop_reason = "stop_sequence";
                                    return false;
                                }
                                if (tc_parser.reached_tool_cap()) {
                                    stop_reason = "tool_use";
                                    return false;
                                }
                            }
                        }
                        if (hf::has_token_repeat_loop(gen_ids)) {
                            if (think.trigger_loop_exit()) return out_tokens < max_tokens;
                            stop_reason = "end_turn";
                            return false;
                        }
                        return out_tokens < max_tokens;
                    };

                    int64_t first_id = cg->sample_next(engine_, sp, 0);
                    bool cont = emit_sse_tok(first_id);
                    flush_ev();
                    uint64_t step_ctr = 1;
                    int64_t pending = first_id;
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                        flush_ev();
                    }

                    AdaptiveSpecController spec;
                    const int spec_bucket = AdaptiveSpecController::context_bucket(pids.size());
                    spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                              static_cast<int>(pids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                    while (cont && sink.is_writable()) {
                        if (engine_.seq_len() + 1 > max_ctx) { stop_reason = "max_tokens"; break; }
                        auto ts0 = std::chrono::steady_clock::now();
                        const int spec_room = engine_.speculative_room(max_ctx, pending);
                        const int gaad_room = max_ctx - engine_.seq_len() - 1;
                        const int64_t gaad_pos = engine_.seq_len();
                        std::vector<int64_t> gaad_draft;
                        if (gaad_lite_on && !cg->active() && gaad_room >= 1) {
                            gaad_draft = gaad_drafter.draft(gaad_content,
                                std::min(gaad_room, GaaDLiteDrafter::kMaxDraftTokens), gaad_pos);
                        }
                        const int64_t spec_stop = gaad_lite_on ? force_tool.stop_token() : -1;
                        const bool can_spec = (gaad_lite_on || !force_tool.active()) && !cg->active() &&
                                              (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                        if (!gaad_draft.empty()) {
                            auto r = engine_.decode_step_speculative_external(pending, gaad_draft.data(),
                                static_cast<int>(gaad_draft.size()), sp, step_ctr++, spec_stop);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            for (int j = 0; j < r.num_emitted && cont; ++j) cont = emit_sse_tok(r.emitted_tokens[j]);
                            flush_ev();
                            pending = r.emitted_tokens[r.num_emitted - 1];
                            gaad_drafter.observe(gaad_pos, r.num_accepted_drafts);
                            spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                        } else if (can_spec) {
                            const int k_req = std::min(spec.cur_k, spec_room);
                            auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++, spec_stop);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            for (int j = 0; j < r.num_emitted && cont; ++j) cont = emit_sse_tok(r.emitted_tokens[j]);
                            flush_ev();
                            pending = r.emitted_tokens[r.num_emitted - 1];
                            spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                        } else {
                            engine_.forward_tokens(&pending, 1, true);
                            pending = cg->sample_next(engine_, sp, step_ctr++);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            cont = emit_sse_tok(pending);
                            flush_ev();
                            spec.observe_m1(step_ms, had_oh);
                        }
                        if (cont && force_tool.due()) {
                            cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                            flush_ev();
                        }
                        if (cont && think.due()) {
                            cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok,
                                                     force_tool.consume_for_think_close());
                            spec.notify_phase_transition();
                            flush_ev();
                        }
                    }
                    if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                    std::string rem = utf8.flush();
                    if (!rem.empty()) {
                        auto [dr, dc] = splitter.feed(rem);
                        if (!dr.empty()) emit_think_delta(dr);
                        if (!dc.empty()) tc_parser.feed(dc, emit_text_delta, emit_tool_block);
                    }
                    auto [fr, fc] = splitter.finish();
                    if (!fr.empty()) emit_think_delta(fr);
                    if (!fc.empty()) {
                        std::string safe_fc = fc;
                        if (stop_win.active()) stop_win.feed(fc, safe_fc);
                        if (!safe_fc.empty()) tc_parser.feed(safe_fc, emit_text_delta, emit_tool_block);
                    }
                    if (stop_win.active()) {
                        std::string tail_stop = stop_win.flush();
                        if (!tail_stop.empty()) tc_parser.feed(tail_stop, emit_text_delta, emit_tool_block);
                    }
                    tc_parser.finish(emit_text_delta, emit_tool_block);
                    close_open_blk();
                    if (tc_parser.emitted_any_tool()) stop_reason = "tool_use";

                    queue_ev("message_delta", {
                        {"type", "message_delta"},
                        {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                        {"usage", {{"output_tokens", out_tokens}}}
                    });
                    queue_ev("message_stop", {{"type", "message_stop"}});
                    flush_ev();
                    sink.done();
                    completed = true;

                    auto t_end = std::chrono::steady_clock::now();
                    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                    double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                    double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;
                    record_request(pids.size(), restored, out_tokens, prefill_ms, decode_ms,
                                   spec.total_spec_steps, spec.total_accepted, spec.total_m1_steps, stop_reason, think.fired, think.used,
                                   rseq, "anthropic", true);
                    std::fprintf(stderr,
                        "[Anthropic #%llu] in=%zu(hit=%d %s) out=%d dec=%.1f tok/s | prefill=%.0fms | stop=%s stream=1\n",
                        static_cast<unsigned long long>(rseq), pids.size(), restored,
                        prefix_hit_log_tag(pids.size(), restored).c_str(), out_tokens, dec_tps, prefill_ms, stop_reason.c_str());
                if (has_visuals) std::fprintf(stderr, "[Anthropic #%llu] visual: decode+embed %.0fms\n", static_cast<unsigned long long>(rseq), visual_ms);
                } catch (const RequestCancelled&) {
                    ++stats_.cancelled;
                    std::fprintf(stderr, "[Anthropic #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
                    sink.done();
                } catch (const std::exception& e) {
                    ++err_count_;
                    std::fprintf(stderr, "[Anthropic #%llu SSE ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                    if (sink.is_writable()) {
                        std::string err_sse = "event: error\ndata: " + nlohmann::json{
                            {"type", "error"},
                            {"error", {{"type", "api_error"}, {"message", e.what()}}}
                        }.dump() + "\n\n";
                        sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                }
                return completed;
            });
    });

    // =========================================================================
    // Phase-1 Multi-Tenant PHOTON-LSA 3-Tier Memory API (/v1/memory/*)
    // =========================================================================
    auto auth_memory_req = [&](const httplib::Request& req, httplib::Response& res) -> std::shared_ptr<const PrincipalPolicy> {
        if (!lsa_memory_) {
            res.status = 503;
            res.set_content(nlohmann::json{{"error", {{"message", "LSA memory disabled (start with --memory-dir)"}}}}.dump(), "application/json");
            return nullptr;
        }
        if (lsa_auth_.enabled()) {
            auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (!pol) {
                ++err_count_;
                res.status = 401;
                res.set_content(nlohmann::json{{"error", {{"message", "Unauthorized: valid Bearer token required"}}}}.dump(), "application/json");
                return nullptr;
            }
            return pol;
        }
        auto fallback_out = std::make_shared<PrincipalPolicy>();
        fallback_out->principal_id = "default";
        fallback_out->write_scope  = "private:default";
        fallback_out->read_scopes  = {"private:default"};
        fallback_out->read_scope_set = {"private:default"};
        return fallback_out;
    };

    svr.Post("/v1/memory/ingest", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;

        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        const std::string text = body.value("text", std::string());
        if (text.empty()) {
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "'text' is required"}}}}.dump(), "application/json");
            return;
        }
        const std::string target_scope = body.value("scope", pol->write_scope);
        if (lsa_auth_.enabled() && !LsaAuthRegistry::can_write(*pol, target_scope)) {
            ++err_count_;
            res.status = 403;
            res.set_content(nlohmann::json{{"error", {{"message", "Forbidden: principal cannot write to scope " + target_scope}}}}.dump(), "application/json");
            return;
        }

        const std::string timestamp = body.value("timestamp", std::string());
        const std::string episode_id = body.value("episode_id",
            "ep_" + std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count()));
        const bool use_photon = body.value("use_photon", true);
        const nlohmann::json metadata = body.value("metadata", nlohmann::json::object());

        auto t0 = std::chrono::steady_clock::now();
        try {
            std::string full_text = text;
            // Scope-invariant episode header: keep the canonical "[Episode <ts> | user: default]"
            // structure for consistent GDN warmup, without embedding raw target_scope (long/hex
            // scopes like session:<user>:<id> pollute early states; scopes are isolated structurally).
            if (!timestamp.empty() && text.rfind("[Episode ", 0) != 0) {
                full_text = "[Episode " + timestamp + " | user: default]\n" + text;
            }
            std::vector<int64_t> ids = tok_.tokenize_segment(full_text, /*allow_special=*/true);
            const int max_ep_toks = std::min(effective_max_ctx() - 64, 32768);
            if (static_cast<int>(ids.size()) > max_ep_toks) ids.resize(static_cast<size_t>(max_ep_toks));
            const int orig_tokens = static_cast<int>(ids.size());
            while ((ids.size() & 3u) != 0u) ids.push_back(tok_.eot_token_id());
            const int n_blks = static_cast<int>(ids.size()) / 4;

            std::vector<uint16_t> full_k_f16, q_dummy;
            double gpu_ms = 0.0;
            {
                (void)cudaSetDevice(cfg_.device_id);  // Ensure correct GPU for multi-GPU setups
                ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
                BusyGuard bg(busy_);
                auto tg0 = std::chrono::steady_clock::now();
                engine_.extract_qsa_indexer_nope(
                    ids.data(), static_cast<int>(ids.size()),
                    /*extract_keys=*/true, /*extract_queries=*/false,
                    /*use_photon=*/use_photon, full_k_f16, q_dummy);
                gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            }

            auto keys_nope64 = pack_qsa_keys_nope64_l05(full_k_f16.data(), n_blks);
            std::vector<std::string> blk_texts;
            blk_texts.reserve(static_cast<size_t>(n_blks));
            for (int b = 0; b < n_blks; ++b) {
                std::vector<int64_t> slice(ids.begin() + b * 4, ids.begin() + (b + 1) * 4);
                blk_texts.push_back(tok_.decode(slice, /*skip_special_tokens=*/true));
            }

            auto ir = lsa_memory_->ingest(
                target_scope, episode_id, timestamp, text,
                orig_tokens, n_blks, keys_nope64.data(), blk_texts, metadata);

            const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            res.set_content(nlohmann::json({
                {"episode_id", ir.episode_id},
                {"scope", ir.scope},
                {"n_tokens", ir.n_tokens},
                {"n_blks", ir.n_blks},
                {"total_scope_episodes", ir.total_scope_episodes},
                {"total_scope_buckets", ir.total_scope_buckets},
                {"gpu_ms", std::round(gpu_ms * 100.0) / 100.0},
                {"index_ms", std::round(ir.index_ms * 100.0) / 100.0},
                {"total_ms", std::round(total_ms * 100.0) / 100.0}
            }).dump(), "application/json");
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 500;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
        }
    });

    svr.Post("/v1/memory/recall", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;

        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        const std::string query = body.value("query", std::string());
        if (query.empty()) {
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "'query' is required"}}}}.dump(), "application/json");
            return;
        }
        const int top_k = std::clamp(body.value("top_k", 5), 1, 50);
        const int top_buckets = std::clamp(body.value("top_buckets", 96), 8, 512);
        const bool include_text = body.value("include_text", false);
        const std::string mode = body.value("mode", std::string("hybrid"));

        std::vector<std::string> req_scopes;
        if (body.contains("scopes") && body["scopes"].is_array()) {
            req_scopes = body["scopes"].get<std::vector<std::string>>();
        }
        std::vector<std::string> allowed_scopes;
        if (lsa_auth_.enabled()) {
            if (!LsaAuthRegistry::resolve_read_scopes(*pol, req_scopes, allowed_scopes)) {
                ++err_count_;
                res.status = 403;
                res.set_content(nlohmann::json{{"error", {{"message", "Forbidden: requested scope not in principal read_scopes"}}}}.dump(), "application/json");
                return;
            }
        } else {
            allowed_scopes = req_scopes.empty() ? pol->read_scopes : req_scopes;
        }

        auto t0 = std::chrono::steady_clock::now();
        try {
            std::vector<float> q_nope64;
            int n_q_vecs = 0;
            double gpu_q_ms = 0.0;
            if (mode != "bm25") {
                // Scope-invariant query prompt WITHOUT raw principal_id or trailing '\nassistant:':
                // keeps canonical GDN warmup header while staying invariant to long/hex principal IDs,
                // so the last 2 tokens remain clean semantic summary tokens (content word + '?').
                const std::string q_prompt = "[Query | user: default]\nuser: " + query;
                std::vector<int64_t> q_ids = tok_.tokenize_segment(q_prompt, /*allow_special=*/true);
                if (q_ids.size() > 512) q_ids.resize(512);
                std::vector<uint16_t> k_dummy, q_full_f16;
                {
                    (void)cudaSetDevice(cfg_.device_id);  // Ensure correct GPU for multi-GPU setups
                    ExclusiveGuard eg(exclusive_waiters_, gen_mtx_, scheduler_.get());
                    BusyGuard bg(busy_);
                    auto tg0 = std::chrono::steady_clock::now();
                    engine_.extract_qsa_indexer_nope(
                        q_ids.data(), static_cast<int>(q_ids.size()),
                        /*extract_keys=*/false, /*extract_queries=*/true,
                        /*use_photon=*/false, k_dummy, q_full_f16);
                    gpu_q_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                }
                q_nope64 = pack_qsa_queries_nope64_l05(q_full_f16.data(), static_cast<int>(q_ids.size()),
                                                       /*trim_end_tokens=*/0, /*num_tail_tokens=*/2);
                n_q_vecs = static_cast<int>(q_nope64.size() / (LsaMemoryBank::NUM_RET_LAYERS * LsaMemoryBank::NOPE_DIM));
            }

            auto hits = lsa_memory_->recall(
                allowed_scopes, query,
                q_nope64.empty() ? nullptr : q_nope64.data(), n_q_vecs,
                top_k, top_buckets, include_text, mode);

            nlohmann::json arr = nlohmann::json::array();
            for (const auto& h : hits) {
                nlohmann::json item = {
                    {"episode_id", h.episode_id},
                    {"scope", h.scope},
                    {"timestamp", h.timestamp},
                    {"score", h.score},
                    {"lsa_score", h.lsa_score},
                    {"bm25_score", h.bm25_score},
                    {"snippet", h.snippet},
                    {"metadata", h.metadata}
                };
                if (include_text) item["text"] = h.text;
                arr.push_back(std::move(item));
            }
            const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            res.set_content(nlohmann::json({
                {"results", arr},
                {"scopes_searched", allowed_scopes},
                {"mode", mode},
                {"gpu_q_ms", std::round(gpu_q_ms * 100.0) / 100.0},
                {"recall_ms", std::round(total_ms * 100.0) / 100.0}
            }).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 500;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
        }
    });

    svr.Get(R"(/v1/memory/episode/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;
        const std::string ep_id = req.matches[1].str();
        std::vector<std::string> search_scopes = pol->read_scopes;
        if (req.has_param("scope")) {
            const std::string q_scope = req.get_param_value("scope");
            if (lsa_auth_.enabled() && !LsaAuthRegistry::can_read(*pol, q_scope)) {
                ++err_count_;
                res.status = 403;
                res.set_content(nlohmann::json{{"error", {{"message", "Forbidden: cannot read scope " + q_scope}}}}.dump(), "application/json");
                return;
            }
            search_scopes = {q_scope};
        }
        LsaEpisodeRecord rec;
        if (!lsa_memory_->get_episode(search_scopes, ep_id, rec)) {
            res.status = 404;
            res.set_content(nlohmann::json{{"error", {{"message", "Episode not found"}}}}.dump(), "application/json");
            return;
        }
        res.set_content(nlohmann::json({
            {"episode_id", rec.episode_id},
            {"scope", rec.scope},
            {"timestamp", rec.timestamp},
            {"n_tokens", rec.n_tokens},
            {"n_blks", rec.n_blks},
            {"text", rec.text},
            {"metadata", rec.metadata}
        }).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
    });

    svr.Post("/v1/memory/drop_scope", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }
        const std::string target_scope = body.value("scope", std::string());
        if (target_scope.empty()) {
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "'scope' is required"}}}}.dump(), "application/json");
            return;
        }
        if (!LsaAuthRegistry::can_drop_scope(*pol, target_scope)) {
            ++err_count_;
            res.status = 403;
            res.set_content(nlohmann::json{{"error", {{"message", "Forbidden: only owned session:<principal>:<id> or ephemeral scopes can be dropped"}}}}.dump(), "application/json");
            return;
        }
        const bool dropped = lsa_memory_->drop_scope(target_scope);
        res.set_content(nlohmann::json({{"dropped", dropped}, {"scope", target_scope}}).dump(), "application/json");
    });

    svr.Post(R"(/v1/memory/forget/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;
        const std::string ep_id = req.matches[1].str();
        if (!lsa_memory_->forget_episode(pol->write_scope, ep_id)) {
            res.status = 404;
            res.set_content(nlohmann::json{{"error", {{"message", "Episode not found in writable scope"}}}}.dump(), "application/json");
            return;
        }
        res.set_content(nlohmann::json({{"forgotten", true}, {"episode_id", ep_id}, {"scope", pol->write_scope}}).dump(), "application/json");
    });

    svr.Post("/v1/memory/compact", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;
        auto t0 = std::chrono::steady_clock::now();
        const bool ok = lsa_memory_->compact_scope(pol->write_scope);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.set_content(nlohmann::json({
            {"compacted", ok},
            {"scope", pol->write_scope},
            {"compact_ms", std::round(ms * 100.0) / 100.0}
        }).dump(), "application/json");
    });

    svr.Get("/v1/memory/stats", [&](const httplib::Request& req, httplib::Response& res) {
        const auto pol = auth_memory_req(req, res);
        if (!pol) return;
        auto st_list = lsa_memory_->stats(pol->read_scopes);
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& s : st_list) {
            arr.push_back({
                {"scope", s.scope},
                {"episodes_live", s.episodes_live},
                {"episodes_tombstoned", s.episodes_tombstoned},
                {"total_blocks", s.total_blocks},
                {"total_tokens", s.total_tokens},
                {"buckets_per_layer", s.buckets_per_layer},
                {"tree_nodes_per_layer", s.tree_nodes_per_layer},
                {"index_kib_fp32", std::round(s.index_kib_fp32 * 100.0) / 100.0}
            });
        }
        res.set_content(nlohmann::json({{"principal", pol->principal_id}, {"scopes", arr}}).dump(), "application/json");
    });

    svr.Post("/v1/memory/reload_acl", [&](const httplib::Request& req, httplib::Response& res) {
        if (!lsa_auth_.enabled() || !lsa_auth_.has_acl_file()) {
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "LSA auth ACL file is not configured (start with --memory-acl)"}}}}.dump(), "application/json");
            return;
        }
        const auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
        if (!pol) {
            ++err_count_;
            res.status = 401;
            res.set_content(nlohmann::json{{"error", {{"message", "Unauthorized: valid Bearer token required"}}}}.dump(), "application/json");
            return;
        }
        // Admin-only endpoint: require explicit admin: true flag on principal
        if (!pol->admin) {
            ++err_count_;
            res.status = 403;
            res.set_content(nlohmann::json{{"error", {{"message", "Forbidden: admin principal required for ACL reload"}}}}.dump(), "application/json");
            return;
        }
        try {
            const size_t count = lsa_auth_.reload_from_file();
            res.set_content(nlohmann::json({
                {"reloaded", true},
                {"principals", count},
                {"generation", lsa_auth_.generation()}
            }).dump(), "application/json");
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
        }
    });

    int idle_spill_s = 30;
    if (const char* is_env = std::getenv("NEFON_IDLE_SPILL_S"); is_env && is_env[0]) {
        idle_spill_s = std::max(0, std::atoi(is_env));
    }
    std::atomic<bool> idle_watcher_stop{false};
    std::thread idle_watcher;
    if (idle_spill_s > 0 && engine_.prefix_ring().enabled() && engine_.prefix_ring().disk_spill().enabled()) {
        idle_watcher = std::thread([this, idle_spill_s, &idle_watcher_stop]() {
            (void)cudaSetDevice(cfg_.device_id);
            while (!idle_watcher_stop.load(std::memory_order_relaxed) &&
                   !stop_requested_.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 20 && !idle_watcher_stop.load(std::memory_order_relaxed) &&
                                !stop_requested_.load(std::memory_order_relaxed); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (idle_watcher_stop.load(std::memory_order_relaxed) ||
                    stop_requested_.load(std::memory_order_relaxed)) break;
                if (!spill_dirty_.load(std::memory_order_relaxed) || busy_.load(std::memory_order_relaxed)) continue;
                const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
                const int64_t last_s = last_activity_s_.load(std::memory_order_relaxed);
                if (last_s <= 0 || (now_s - last_s) < idle_spill_s) continue;
                std::unique_lock<std::mutex> lk(gen_mtx_, std::try_to_lock);
                if (!lk.owns_lock()) continue;
                if (!spill_dirty_.load(std::memory_order_relaxed)) continue;
                engine_.prefix_ring().spill_all_live_to_disk();
                engine_.prefix_ring().flush_disk_spill();
                spill_dirty_.store(false, std::memory_order_relaxed);
            }
        });
    }

    std::fprintf(stderr, "[Server] HyperFold-3090 (100%% C++20/CUDA) listening on http://%s:%d/v1 (OpenAI + Anthropic Messages API, Web UI: http://%s:%d/, model=%s)\n",
                 cfg_.host.c_str(), cfg_.port, cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_ = nullptr;
    idle_watcher_stop.store(true, std::memory_order_relaxed);
    if (idle_watcher.joinable()) idle_watcher.join();
}

} // namespace hf
