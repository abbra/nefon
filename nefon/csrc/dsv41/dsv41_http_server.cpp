#include "dsv41_http_server.hpp"
#include "dsv41_loop_guard.hpp"
#include "dsv41_dsml.hpp"
#include "http_common.hpp"
#include "web_tools.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <deque>
#include <httplib.h>
#include <json.hpp>
#include <stdexcept>
#include <thread>

namespace hf {
namespace dsv41 {

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

bool const_time_eq(const std::string& a, const std::string& b) {
    const size_t n = std::max(a.size(), b.size());
    unsigned char diff = static_cast<unsigned char>(a.size() ^ b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0u;
}

std::string trim_ws(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

std::string extract_api_key(const httplib::Request& req) {
    if (req.has_header("Authorization")) {
        std::string auth = trim_ws(req.get_header_value("Authorization"));
        if (auth.size() > 7 &&
            (auth[0] == 'B' || auth[0] == 'b') && (auth[1] == 'E' || auth[1] == 'e') &&
            (auth[2] == 'A' || auth[2] == 'a') && (auth[3] == 'R' || auth[3] == 'r') &&
            (auth[4] == 'E' || auth[4] == 'e') && (auth[5] == 'R' || auth[5] == 'r') &&
            auth[6] == ' ') {
            return trim_ws(auth.substr(7));
        }
    }
    if (req.has_header("x-api-key")) {
        return trim_ws(req.get_header_value("x-api-key"));
    }
    return {};
}

int64_t now_epoch_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string safe_dump(const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string safe_dump_ojson(const ojson& j) {
    return j.dump(-1, ' ', false, ojson::error_handler_t::replace);
}

bool match_stop_sequence(const std::string& text, const std::vector<std::string>& stops, size_t& cut_pos) {
    cut_pos = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        const size_t p = text.find(s);
        if (p != std::string::npos && (cut_pos == std::string::npos || p < cut_pos)) {
            cut_pos = p;
        }
    }
    return cut_pos != std::string::npos;
}

int budget_tokens_to_effort(int budget) {
    if (budget <= 0) return 75;
    if (budget <= 2048) return 25;
    if (budget <= 4096) return 50;
    if (budget <= 8192) return 60;
    if (budget <= 16384) return 75;
    if (budget <= 32768) return 90;
    return 100;
}

std::string extract_last_user_text_for_intent(const ojson& body) {
    if (!body.contains("messages") || !body["messages"].is_array()) return {};
    const auto& msgs = body["messages"];
    for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
        const auto& m = msgs[static_cast<size_t>(i)];
        if (!m.is_object() || m.value("role", "") != "user") continue;
        if (!m.contains("content")) return {};
        if (m["content"].is_string()) return m["content"].get<std::string>();
        if (m["content"].is_array()) {
            std::string acc;
            for (const auto& b : m["content"]) {
                if (b.is_object() && b.value("type", "") == "text" && b.contains("text") && b["text"].is_string()) {
                    acc += b["text"].get<std::string>() + " ";
                }
            }
            return acc;
        }
        return {};
    }
    return {};
}

int parse_request_effort_pct(const ojson& body) {
    int eff = 75;
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto& th = body["thinking"];
        if (th.contains("budget_tokens") && th["budget_tokens"].is_number_integer()) {
            eff = budget_tokens_to_effort(th["budget_tokens"].get<int>());
        }
    }
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("reasoning_effort") && !kw["reasoning_effort"].is_null()) {
            if (kw["reasoning_effort"].is_number_integer()) eff = std::clamp(kw["reasoning_effort"].get<int>(), 1, 100);
            else if (kw["reasoning_effort"].is_string()) eff = Dsv41Tokenizer::parse_reasoning_effort(kw["reasoning_effort"].get<std::string>(), nullptr);
        }
    }
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        if (body["reasoning_effort"].is_number_integer()) eff = std::clamp(body["reasoning_effort"].get<int>(), 1, 100);
        else if (body["reasoning_effort"].is_string()) eff = Dsv41Tokenizer::parse_reasoning_effort(body["reasoning_effort"].get<std::string>(), nullptr);
    }
    return eff;
}

bool detect_creative_intent(const std::string& raw) {
    if (raw.empty()) return false;
    std::string lo;
    lo.reserve(raw.size());
    for (unsigned char c : raw) lo.push_back(static_cast<char>(std::tolower(c)));
    static const char* kCues[] = {
        "làm thơ", "bài thơ", "lục bát", "đường luật", "thơ tự do", "song thất", "viết thơ",
        "sáng tác", "bài hát", "ca khúc", "làm nhạc", "viết nhạc", "hòa âm", "phối khí",
        "truyện ngắn", "viết truyện", "kể chuyện", "kể cho tôi một câu chuyện", "tiểu thuyết",
        "sonnet", "poem", "poetry", "lyrics", "short story", "write a story", "write a song",
        "compose a", "ballad", "indie folk", "neo-soul", "cinematic anthem"
    };
    for (const char* k : kCues) {
        if (lo.find(k) != std::string::npos) return true;
    }
    return false;
}

void apply_v4_effort_and_creative_policy(
    const ojson& req_body, bool has_tools, bool has_images, bool has_explicit_temp, Dsv41GenParams& params
) {
    params.reasoning_effort = parse_request_effort_pct(req_body);
    const std::string utxt = extract_last_user_text_for_intent(req_body);
    const bool is_creative = detect_creative_intent(utxt);
    std::string lo_u;
    lo_u.reserve(utxt.size());
    for (unsigned char c : utxt) lo_u.push_back(static_cast<char>(std::tolower(c)));

    auto has_any_cue = [&](const char* const* cues, size_t n) -> bool {
        for (size_t i = 0; i < n; ++i) {
            if (lo_u.find(cues[i]) != std::string::npos) return true;
        }
        return false;
    };

    static const char* const kStrict[] = {
        "lục bát", "đường luật", "song thất", "thất ngôn", "sonnet",
        "python", "webaudio", "web audio", "html", "javascript", ".wav", "wav ", "code", "script"
    };
    const bool is_strict_or_code = has_any_cue(kStrict, sizeof(kStrict) / sizeof(kStrict[0]));

    static const char* const kSpatialOrGame[] = {
        "3d", "three.js", "three.module", "webgl", "shader", "mesh", "aabb", "scene", "building",
        "house", "bridge", "pagoda", "lighthouse", "physics", "gravity", "collision", "overhang",
        "raylib", "ebiten", "g3n", "golang", "game", "kiến trúc", "không gian", "vật lý", "ngôi nhà",
        "cầu ", "mái ", "tầng ", "lơ lửng", "xuyên khối", "typography", "font", "finalize", "hoàn thiện",
        "polish", "rã rời", "hud"
    };
    const bool is_spatial_or_game = has_any_cue(kSpatialOrGame, sizeof(kSpatialOrGame) / sizeof(kSpatialOrGame[0]));

    static const char* const kVisualCritique[] = {
        "critic", "critique", "audit", "inspect", "defect", "review", "forensic", "structural",
        "kiểm tra", "giám định", "soi", "đánh giá", "lỗi", "render", "screenshot", "3d", "ui", "hud"
    };
    const bool is_visual_critique = has_images && has_any_cue(kVisualCritique, sizeof(kVisualCritique) / sizeof(kVisualCritique[0]));

    // Only apply tool-mode deep thinking when the latest message is an actual user request (never slow down tool-result echo turns)
    const bool last_is_user = [&]() {
        if (!req_body.contains("messages") || !req_body["messages"].is_array() || req_body["messages"].empty()) return false;
        const auto& last = req_body["messages"].back();
        return last.is_object() && last.value("role", "") == "user";
    }();

    static const bool no_creative_samp = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_CREATIVE_SAMPLER");
        return (e && std::strcmp(e, "1") == 0);
    }();
    if (!no_creative_samp && !has_tools && !has_images && !has_explicit_temp && is_creative && !is_strict_or_code) {
        params.creative_post_think = true;
    }

    // Detect Vietnamese UTF-8 (Latin Extended Additional U+1EA0..U+1EF9: 0xE1 0xBA/0xBB) where 1 char ~ 0.9 BPE tok
    const bool is_vi_utf8 = [&]() {
        int vi_hits = 0;
        for (size_t i = 0; i + 1 < utxt.size(); ++i) {
            const unsigned char b0 = static_cast<unsigned char>(utxt[i]);
            const unsigned char b1 = static_cast<unsigned char>(utxt[i + 1]);
            if (b0 == 0xE1 && (b1 == 0xBA || b1 == 0xBB)) {
                if (++vi_hits >= 3) return true;
            }
        }
        return false;
    }();

    static const bool no_min_think = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_MIN_THINK");
        return (e && std::strcmp(e, "1") == 0);
    }();
    if (!no_min_think && params.started_in_thinking) {
        if (!has_tools && !has_images && params.reasoning_effort >= 90) {
            if (is_spatial_or_game || is_strict_or_code) {
                // Proven V5 budget (500 min_think, 900 think_budget) avoids cutting G3/G10 planning early!
                const int target = (params.reasoning_effort >= 100) ? 500 : 200;
                params.min_think_tokens = std::min(target, std::max(0, params.max_tokens / 4));
            } else if (is_creative || utxt.size() >= 95) {
                // Keep <= 520 BPE tokens so Dsv41LoopGuard never triggers premature ForceCloseThink
                const int target = (params.reasoning_effort >= 100) ? 520 : 200;
                params.min_think_tokens = std::min(target, std::max(0, params.max_tokens / 4));
            }
        } else if (is_visual_critique && params.reasoning_effort >= 95) {
            // V5 Visual-Structural Forensics Deep-Think at max effort (even with has_tools=true in dsh!);
            // high-effort single-defect audits (G2/G9B) complete naturally without false-positive overthinking.
            const int target = is_vi_utf8 ? 640 : 340;
            params.min_think_tokens = std::min(target, std::max(0, params.max_tokens / 4));
        } else if (has_tools && last_is_user && !has_images && is_spatial_or_game && params.reasoning_effort >= 90 && utxt.size() >= 120) {
            // V5 Architectural / 3D / Physics / Go-Game / Finalize Deep-Think inside dsh (zero slowdown on simple bash/read-file!)
            const int target = (params.reasoning_effort >= 100) ? (is_vi_utf8 ? 700 : 380) : (is_vi_utf8 ? 420 : 240);
            params.min_think_tokens = std::min(target, std::max(0, params.max_tokens / 4));
        }
    }

    static const bool no_think_res = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_THINK_RESERVE");
        return (e && std::strcmp(e, "1") == 0);
    }();
    if (!no_think_res && params.started_in_thinking && params.think_budget_tokens == 0 && params.max_tokens >= 512) {
        if (!has_tools && !has_images && params.reasoning_effort <= 50) {
            // "minimal"=25, "low"=50 -> cap thinking tightly so low effort stays genuinely fast & elastic!
            params.think_budget_tokens = 140;
        } else if ((is_spatial_or_game || is_strict_or_code) && !has_images) {
            // Reserve >= 80-89% of budget (e.g. >= 7,292 toks on 8K, >= 3,277 on 4K) so Three.js / Go / HTML NEVER truncate!
            const int base_tb = std::min(900, std::max(512, params.max_tokens / 5));
            params.think_budget_tokens = std::max(base_tb, params.min_think_tokens + 180);
        } else if (is_creative && !has_tools && !has_images) {
            params.think_budget_tokens = std::min(2200, std::max(512, (params.max_tokens * 3) / 5));
        } else {
            params.think_budget_tokens = std::min(4096, std::max(512, (params.max_tokens * 3) / 4));
        }
    }
}

Dsv41EncodedPrompt encode_openai_request(
    const Dsv41Tokenizer& tok,
    const ojson& body,
    bool& out_thinking_mode,
    int& out_effort
) {
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        throw std::invalid_argument("messages array is required");
    }

    bool enable_thinking = true;
    int effort = 75;
    bool drop_thinking = true;

    const std::string req_model = body.value("model", "");
    if (req_model.size() >= 8 && req_model.compare(req_model.size() - 8, 8, "-instant") == 0) {
        enable_thinking = false;
    } else if (req_model.size() >= 5 && req_model.compare(req_model.size() - 5, 5, "-fast") == 0) {
        effort = 50;
    } else if (req_model.size() >= 5 && req_model.compare(req_model.size() - 5, 5, "-deep") == 0) {
        effort = 100;
    }

    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        enable_thinking = body["enable_thinking"].get<bool>();
    }
    if (body.contains("drop_thinking") && body["drop_thinking"].is_boolean()) {
        drop_thinking = body["drop_thinking"].get<bool>();
    }
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto& th = body["thinking"];
        const std::string tt = th.value("type", "");
        if (tt == "disabled") enable_thinking = false;
        else if (tt == "enabled" || tt == "adaptive") {
            enable_thinking = true;
            if (th.contains("budget_tokens") && th["budget_tokens"].is_number_integer()) {
                effort = budget_tokens_to_effort(th["budget_tokens"].get<int>());
            }
        }
    }
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("thinking") && kw["thinking"].is_boolean()) enable_thinking = kw["thinking"].get<bool>();
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) enable_thinking = kw["enable_thinking"].get<bool>();
        if (kw.contains("drop_thinking") && kw["drop_thinking"].is_boolean()) drop_thinking = kw["drop_thinking"].get<bool>();
        if (kw.contains("reasoning_effort") && !kw["reasoning_effort"].is_null()) {
            if (kw["reasoning_effort"].is_number_integer()) effort = std::clamp(kw["reasoning_effort"].get<int>(), 1, 100);
            else if (kw["reasoning_effort"].is_string()) {
                bool dis = false;
                int e = Dsv41Tokenizer::parse_reasoning_effort(kw["reasoning_effort"].get<std::string>(), &dis);
                if (dis) enable_thinking = false; else effort = e;
            }
        }
    }
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        if (body["reasoning_effort"].is_number_integer()) {
            effort = std::clamp(body["reasoning_effort"].get<int>(), 1, 100);
        } else if (body["reasoning_effort"].is_string()) {
            bool dis = false;
            int e = Dsv41Tokenizer::parse_reasoning_effort(body["reasoning_effort"].get<std::string>(), &dis);
            if (dis) enable_thinking = false; else effort = e;
        }
    }

    ojson case_obj = ojson::object();
    case_obj["thinking_mode"] = enable_thinking ? "thinking" : "chat";
    case_obj["reasoning_effort"] = effort;
    case_obj["drop_thinking"] = drop_thinking;

    ojson msgs = body["messages"];
    for (auto& m : msgs) {
        if (m.is_object() && m.contains("role") && m["role"].is_string() && m["role"].get<std::string>() == "developer") {
            m["role"] = "system";
        }
    }
    bool suppress_tools = false;
    if (body.contains("tool_choice") && body["tool_choice"].is_string() && body["tool_choice"].get<std::string>() == "none") {
        suppress_tools = true;
    }
    const bool has_tools = !suppress_tools && body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
    const bool has_rf = body.contains("response_format") && body["response_format"].is_object();
    const bool has_sys = !msgs.empty() && msgs[0].is_object() && msgs[0].value("role", "") == "system";
    const bool has_img_msg = [&]() {
        for (const auto& m : msgs) {
            if (m.is_object() && m.contains("content") && m["content"].is_array()) {
                for (const auto& p : m["content"]) {
                    if (p.is_object() && (p.value("type", "") == "image_url" || p.value("type", "") == "image")) return true;
                }
            }
        }
        return false;
    }();
    static const bool no_low_concise = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_LOW_CONCISE");
        return (e && std::strcmp(e, "1") == 0);
    }();
    if ((has_tools || has_rf) && !has_sys) {
        ojson sm = ojson::object();
        sm["role"] = "system";
        sm["content"] = "";
        msgs.insert(msgs.begin(), std::move(sm));
    } else if (!no_low_concise && enable_thinking && effort <= 50 && !has_tools && !has_rf && !has_sys && !has_img_msg) {
        // Genuine effort-elasticity for "low"(50)/"minimal"(25): match user language for crisp concise output.
        const std::string ut = extract_last_user_text_for_intent(body);
        int vi_hits = 0;
        for (size_t i = 0; i + 1 < ut.size(); ++i) {
            const unsigned char b0 = static_cast<unsigned char>(ut[i]);
            const unsigned char b1 = static_cast<unsigned char>(ut[i + 1]);
            if (b0 == 0xE1 && (b1 == 0xBA || b1 == 0xBB)) { if (++vi_hits >= 3) break; }
        }
        ojson sm = ojson::object();
        sm["role"] = "system";
        sm["content"] = (vi_hits >= 3)
            ? "Trả lời ngắn gọn, súc tích, đúng trọng tâm (khoảng 180–260 từ nếu là câu hỏi phân tích/tư vấn; cực ngắn nếu là lệnh nhanh)."
            : "Respond concisely and directly with key points only (around 150–240 words for analytical questions; brief for quick commands).";
        msgs.insert(msgs.begin(), std::move(sm));
    }
    if (has_tools) msgs[0]["tools"] = body["tools"];
    if (has_rf) msgs[0]["response_format"] = body["response_format"];
    case_obj["messages"] = std::move(msgs);

    out_thinking_mode = enable_thinking;
    out_effort = effort;
    return tok.encode_chat_json(safe_dump_ojson(case_obj), enable_thinking ? "thinking" : "chat", true);
}

ojson anthropic_to_openai_body(const ojson& ab) {
    ojson ob = ojson::object();
    ob["model"] = ab.value("model", "");
    ob["max_tokens"] = ab.value("max_tokens", 1024);
    if (ab.contains("temperature")) ob["temperature"] = ab["temperature"];
    if (ab.contains("top_p")) ob["top_p"] = ab["top_p"];
    if (ab.contains("top_k")) ob["top_k"] = ab["top_k"];
    if (ab.contains("stop_sequences")) ob["stop"] = ab["stop_sequences"];
    if (ab.contains("stream")) ob["stream"] = ab["stream"];
    if (ab.contains("thinking")) {
        ob["thinking"] = ab["thinking"];
    } else {
        ob["enable_thinking"] = false;
    }
    if (ab.contains("output_config") && ab["output_config"].is_object() &&
        ab["output_config"].contains("effort") && !ab["output_config"]["effort"].is_null()) {
        ob["reasoning_effort"] = ab["output_config"]["effort"];
    }
    if (ab.contains("tools") && ab["tools"].is_array() && !ab["tools"].empty()) {
        ojson otools = ojson::array();
        for (const auto& t : ab["tools"]) {
            if (!t.is_object()) continue;
            ojson fn = ojson::object();
            fn["name"] = t.value("name", "");
            if (t.contains("description")) fn["description"] = t["description"];
            if (t.contains("input_schema")) fn["parameters"] = t["input_schema"];
            ojson wrap = ojson::object();
            wrap["type"] = "function";
            wrap["function"] = std::move(fn);
            otools.push_back(std::move(wrap));
        }
        ob["tools"] = std::move(otools);
    }

    ojson omsgs = ojson::array();
    if (ab.contains("system")) {
        std::string sys_txt;
        if (ab["system"].is_string()) sys_txt = ab["system"].get<std::string>();
        else if (ab["system"].is_array()) {
            for (const auto& b : ab["system"]) {
                if (b.is_object() && b.value("type", "") == "text") {
                    if (!sys_txt.empty()) sys_txt += "\n\n";
                    sys_txt += b.value("text", "");
                }
            }
        }
        ojson sm = ojson::object(); sm["role"] = "system"; sm["content"] = sys_txt;
        omsgs.push_back(std::move(sm));
    }

    if (ab.contains("messages") && ab["messages"].is_array()) {
        for (const auto& m : ab["messages"]) {
            const std::string role = m.value("role", "user");
            if (!m.contains("content") || m["content"].is_string()) {
                ojson om = ojson::object();
                om["role"] = role;
                om["content"] = m.contains("content") ? m["content"].get<std::string>() : "";
                omsgs.push_back(std::move(om));
                continue;
            }
            if (role == "assistant") {
                std::string text, thinking;
                ojson tcs = ojson::array();
                for (const auto& b : m["content"]) {
                    if (!b.is_object()) continue;
                    const std::string bt = b.value("type", "");
                    if (bt == "text") text += b.value("text", "");
                    else if (bt == "thinking") thinking += b.value("thinking", "");
                    else if (bt == "tool_use") {
                        ojson tc = ojson::object();
                        tc["id"] = b.value("id", "");
                        tc["type"] = "function";
                        ojson fn = ojson::object();
                        fn["name"] = b.value("name", "");
                        fn["arguments"] = b.contains("input") ? safe_dump_ojson(b["input"]) : "{}";
                        tc["function"] = std::move(fn);
                        tcs.push_back(std::move(tc));
                    }
                }
                ojson om = ojson::object();
                om["role"] = "assistant";
                om["content"] = text;
                if (!thinking.empty()) om["reasoning_content"] = thinking;
                if (!tcs.empty()) om["tool_calls"] = std::move(tcs);
                omsgs.push_back(std::move(om));
            } else {
                ojson ublocks = ojson::array();
                for (const auto& b : m["content"]) {
                    if (!b.is_object()) continue;
                    const std::string bt = b.value("type", "");
                    if (bt == "tool_result") {
                        ojson tb = ojson::object();
                        tb["type"] = "tool_result";
                        tb["tool_use_id"] = b.value("tool_use_id", "");
                        if (b.contains("content")) tb["content"] = b["content"];
                        else tb["content"] = "";
                        ublocks.push_back(std::move(tb));
                    } else {
                        ublocks.push_back(b);
                    }
                }
                ojson om = ojson::object();
                om["role"] = role;
                om["content_blocks"] = std::move(ublocks);
                omsgs.push_back(std::move(om));
            }
        }
    }
    ob["messages"] = std::move(omsgs);
    return ob;
}

void populate_dsh_headers(const httplib::Request& req, Dsv41GenParams& params) {
    if (req.has_header("x-deepseek-harness-session-id")) params.session_id = req.get_header_value("x-deepseek-harness-session-id");
    if (req.has_header("x-deepseek-harness-parent-session-id")) params.parent_session_id = req.get_header_value("x-deepseek-harness-parent-session-id");
    if (req.has_header("x-deepseek-harness-user-id")) params.user_id = req.get_header_value("x-deepseek-harness-user-id");
    if (req.has_header("x-deepseek-harness-compact")) {
        const std::string v = req.get_header_value("x-deepseek-harness-compact");
        params.is_compact = (v == "1" || v == "true");
    }
    if (req.has_header("x-deepseek-harness-priority")) {
        const std::string v = req.get_header_value("x-deepseek-harness-priority");
        if (v == "high" || v == "urgent" || v == "0") params.priority_lane = 0;
        else if (v == "normal" || v == "interactive" || v == "1") params.priority_lane = 1;
        else if (v == "low" || v == "background" || v == "2") params.priority_lane = 2;
    }
}

void set_nefon_resp_headers(httplib::Response& res, const Dsv41GenResult& r, bool paged_kv,
                            const std::string& req_id = {}) {
    res.set_header("x-nefon-cached-tokens", std::to_string(r.cached_prompt_tokens));
    res.set_header("x-nefon-prompt-tokens", std::to_string(r.prompt_tokens));
    res.set_header("x-nefon-paged-kv", paged_kv ? "1" : "0");
    if (r.spec_steps > 0) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(r.spec_accepted) / r.spec_steps);
        res.set_header("x-nefon-spec-accept-rate", buf);
    }
    const auto pcls = classify_prefix_hit(
        static_cast<size_t>(std::max(0, r.prompt_tokens)),
        static_cast<size_t>(std::max(0, r.cached_prompt_tokens)));
    http_common::set_nefon_telemetry_headers(
        res,
        static_cast<size_t>(std::max(0, r.cached_prompt_tokens)),
        prefix_hit_class_name(pcls),
        static_cast<uint64_t>(std::max(0, r.spec_accepted)),
        static_cast<uint64_t>(std::max(0, r.spec_steps)));
    res.set_header("X-Nefon-Prefix-Class", prefix_hit_class_name(pcls));
    if (!req_id.empty()) res.set_header("X-Nefon-Request-Id", req_id);
    if (r.gen_ids.size() > 1 && r.decode_ms > 0.0) {
        char tbuf[32];
        std::snprintf(tbuf, sizeof(tbuf), "%.1f", (r.gen_ids.size() - 1) * 1000.0 / r.decode_ms);
        res.set_header("X-Nefon-Decode-Tps", tbuf);
    }
}

json make_timings(const Dsv41GenResult& r) {
    const double dec_tps = (r.gen_ids.size() > 1 && r.decode_ms > 0.0)
        ? ((r.gen_ids.size() - 1) * 1000.0 / r.decode_ms) : 0.0;
    const double pre_tps = (r.prefill_ms > 0.0)
        ? (std::max(0, r.prompt_tokens - r.cached_prompt_tokens) * 1000.0 / r.prefill_ms) : 0.0;
    return {
        {"prompt_ms", r.prefill_ms},
        {"prefill_ms", r.prefill_ms},
        {"prompt_per_second", pre_tps},
        {"predicted_ms", r.decode_ms},
        {"decode_ms", r.decode_ms},
        {"predicted_per_second", dec_tps},
        {"prefix_cached_tokens", r.cached_prompt_tokens},
        {"cached_tokens", r.cached_prompt_tokens},
        {"used_photon", r.used_photon},
        {"spec_steps", r.spec_steps},
        {"spec_drafted", r.spec_drafted},
        {"spec_accepted", r.spec_accepted},
        {"avg_accepted", r.spec_steps > 0 ? static_cast<double>(r.spec_accepted) / r.spec_steps : 0.0},
        {"dsml_trie_steps", r.dsml_trie_steps},
        {"dsml_trie_accepted", r.dsml_trie_accepted}
    };
}

} // namespace

Dsv41HttpServer::Dsv41HttpServer(
    Dsv41Engine& engine,
    const Dsv41Tokenizer& tokenizer,
    const ServerConfig& cfg
)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), svr_(std::make_unique<httplib::Server>()) {
    if (cfg_.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
        cfg_.model_id = "deepseek-v4.1-flash-1214";
    }
    if (cfg_.vision_max_attachments == 16) {
        // Default ServerConfig is 16 (sized for smaller Qwen4 requests); agent harnesses like DeepSeek Harness
        // routinely retain 20-100+ screenshots across long sessions, so raise dsv41's default unless explicitly overridden.
        cfg_.vision_max_attachments = 128;
    }
    if (const char* vm = std::getenv("NEFON_DSV41_VISION_MAX_ATTACHMENTS"); vm && vm[0] >= '1' && vm[0] <= '9') {
        cfg_.vision_max_attachments = std::max(1, std::atoi(vm));
    }
    if (const char* vc = std::getenv("NEFON_DSV41_VISION_CACHE_MB"); vc && vc[0] != '\0') {
        const long long mb = std::atoll(vc);
        vision_cache_limit_bytes_ = (mb <= 0) ? 0ULL : (static_cast<size_t>(mb) << 20);
    }
    if (cfg_.vision_enabled && !cfg_.model_dir.empty() && Dsv41VisionEncoder::has_vision_weights(cfg_.model_dir)) {
        vision_available_ = true;
    }
    if (const char* dt = std::getenv("NEFON_DSV41_DSPARK_TREE"); dt && dt[0] == '1') {
        dspark_tree_enabled_.store(true, std::memory_order_relaxed);
    }
    if (const char* tn = std::getenv("NEFON_DSV41_TREE_MAX_NODES"); tn && tn[0] >= '3' && tn[0] <= '8') {
        tree_max_nodes_.store(std::clamp(std::atoi(tn), 3, 8), std::memory_order_relaxed);
    }
    if (const char* wc = std::getenv("NEFON_DSV41_WIDECOPY"); wc && wc[0] == '0') {
        widecopy_max_k_.store(7, std::memory_order_relaxed);
    } else if (const char* wmk = std::getenv("NEFON_DSV41_WIDECOPY_MAX_K"); wmk && wmk[0] >= '1' && wmk[0] <= '9') {
        widecopy_max_k_.store(std::clamp(std::atoi(wmk), 7, Dsv41KvState::kMaxSpecBackup - 1), std::memory_order_relaxed);
    }
}

static uint64_t fnv1a_str(const std::string& s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::shared_ptr<const GrammarVocabIndex> Dsv41HttpServer::get_grammar_vocab() {
    std::lock_guard<std::mutex> lk(grammar_vocab_mtx_);
    if (!grammar_vocab_) {
        grammar_vocab_ = GrammarVocabIndex::from_decoder(
            tok_.vocab_size(),
            tok_.eos_token_id(),
            [this](int64_t id) { return tok_.decode_token(static_cast<int32_t>(id)); },
            [this](int64_t id) { return tok_.is_special_token(static_cast<int32_t>(id)); });
    }
    return grammar_vocab_;
}

void Dsv41HttpServer::record_completed_request(
    uint64_t req_id, const char* api, size_t prompt_toks,
    const Dsv41GenResult& r, const std::string& finish_reason, bool stream
) {
    const size_t hit_toks = static_cast<size_t>(std::max(0, r.cached_prompt_tokens));
    const size_t out_toks = r.gen_ids.size();
    const size_t dec_toks = (out_toks > 1) ? (out_toks - 1) : 0;
    total_completed_.fetch_add(1, std::memory_order_relaxed);
    total_prompt_tokens_.fetch_add(prompt_toks, std::memory_order_relaxed);
    total_cached_tokens_.fetch_add(hit_toks, std::memory_order_relaxed);
    total_output_tokens_.fetch_add(out_toks, std::memory_order_relaxed);
    total_decode_tokens_.fetch_add(dec_toks, std::memory_order_relaxed);
    total_spec_steps_.fetch_add(static_cast<uint64_t>(std::max(0, r.spec_steps)), std::memory_order_relaxed);
    total_spec_accepted_.fetch_add(static_cast<uint64_t>(std::max(0, r.spec_accepted)), std::memory_order_relaxed);
    total_prefill_us_.fetch_add(static_cast<uint64_t>(std::max(0.0, r.prefill_ms * 1000.0)), std::memory_order_relaxed);
    total_decode_us_.fetch_add(static_cast<uint64_t>(std::max(0.0, r.decode_ms * 1000.0)), std::memory_order_relaxed);
    const auto pcls = prefix_telemetry_.record(prompt_toks, hit_toks);

    LiveTelemetry::RequestRecord rec;
    rec.id = req_id;
    rec.ts_ms = LiveTelemetry::now_ms();
    rec.api = api ? api : "openai";
    rec.in_tokens = prompt_toks;
    rec.prefix_hit = hit_toks;
    rec.out_tokens = out_toks;
    rec.prefill_ms = r.prefill_ms;
    rec.decode_ms = r.decode_ms;
    rec.spec_steps = static_cast<uint64_t>(std::max(0, r.spec_steps));
    rec.spec_accepted = static_cast<uint64_t>(std::max(0, r.spec_accepted));
    rec.finish_reason = finish_reason;
    rec.stream = stream;
    telemetry_.record_history(std::move(rec));

    const double dec_tps = (dec_toks > 0 && r.decode_ms > 0.0) ? (dec_toks * 1000.0 / r.decode_ms) : 0.0;
    log_ring_.push("request_done", {
        {"req_id", req_id},
        {"api", api ? api : "openai"},
        {"prompt_tokens", prompt_toks},
        {"prefix_hit", hit_toks},
        {"prefix_class", prefix_hit_class_name(pcls)},
        {"output_tokens", out_toks},
        {"prefill_ms", std::round(r.prefill_ms * 10.0) / 10.0},
        {"decode_ms", std::round(r.decode_ms * 10.0) / 10.0},
        {"decode_tps", std::round(dec_tps * 10.0) / 10.0},
        {"spec_steps", r.spec_steps},
        {"spec_accepted", r.spec_accepted},
        {"finish_reason", finish_reason},
        {"stream", stream}
    });
}

std::shared_ptr<const DsmlTrieDrafter> Dsv41HttpServer::get_or_compile_dsml_trie(const std::string& tools_json) {
    if (tools_json.empty()) return nullptr;
    const uint64_t h = fnv1a_str(tools_json);
    {
        std::lock_guard<std::mutex> lk(dsml_cache_mtx_);
        auto it = dsml_trie_cache_.find(h);
        if (it != dsml_trie_cache_.end()) return it->second;
    }
    auto dr = std::make_shared<DsmlTrieDrafter>();
    dr->compile(tools_json, [this](const std::string& s) { return tok_.encode(s, false); }, tok_.dsml_token_id());
    if (!dr->enabled()) return nullptr;
    {
        std::lock_guard<std::mutex> lk(dsml_cache_mtx_);
        if (dsml_trie_cache_.size() >= 32) dsml_trie_cache_.clear();
        dsml_trie_cache_[h] = dr;
    }
    return dr;
}

Dsv41HttpServer::PreparedVisuals Dsv41HttpServer::prepare_visuals(const Dsv41EncodedPrompt& ep) {
    PreparedVisuals pv;
    if (ep.image_sources.empty()) {
        pv.expanded_ids = ep.token_ids;
        return pv;
    }
    if (!vision_available_) {
        throw std::invalid_argument("Vision encoder is disabled or vision weights are missing");
    }
    if (static_cast<int>(ep.image_sources.size()) > cfg_.vision_max_attachments) {
        throw std::invalid_argument(
            "Too many image attachments (got " + std::to_string(ep.image_sources.size()) +
            ", max " + std::to_string(cfg_.vision_max_attachments) +
            "; pass --vision-max-attachments to raise)");
    }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n_imgs = ep.image_sources.size();
    std::vector<uint64_t> hashes(n_imgs);
    std::vector<std::shared_ptr<const Dsv41EncodedImage>> imgs(n_imgs);
    std::vector<size_t> miss_indices;
    miss_indices.reserve(n_imgs);

    for (size_t i = 0; i < n_imgs; ++i) hashes[i] = fnv1a_str(ep.image_sources[i]);

    if (vision_cache_limit_bytes_ > 0) {
        std::lock_guard<std::mutex> clk(vision_cache_mtx_);
        for (size_t i = 0; i < n_imgs; ++i) {
            VisionCacheKey k{hashes[i], ep.image_sources[i]};
            auto it = vision_index_.find(k);
            if (it != vision_index_.end()) {
                vision_lru_.splice(vision_lru_.begin(), vision_lru_, it->second);
                imgs[i] = it->second->img;
                ++pv.cache_hits;
            } else {
                miss_indices.push_back(i);
            }
        }
    } else {
        for (size_t i = 0; i < n_imgs; ++i) miss_indices.push_back(i);
    }

    // 4-GPU parallel async vision encoding: zero acquire_exclusive() stall on active LLM decode!
    if (!miss_indices.empty()) {
        VisualSourcePolicy pol;
        pol.allow_data_uri = true;
        pol.allow_http = cfg_.vision_allow_http;
        pol.allow_local_file = cfg_.vision_allow_local_files;

        {
            std::lock_guard<std::mutex> ilk(vision_init_mtx_);
            if (!vision_) {
                vision_ = std::make_unique<Dsv41VisionEncoder>();
                vision_->load(cfg_.model_dir);
            }
        }

        // Deduplicate misses within this request
        struct UniqueMiss {
            VisionCacheKey key;
            std::vector<size_t> slots;
            std::shared_ptr<const Dsv41EncodedImage> encoded;
        };
        std::vector<UniqueMiss> unique_misses;
        std::unordered_map<VisionCacheKey, size_t, VisionCacheKeyHash> um_idx;
        for (size_t i : miss_indices) {
            VisionCacheKey k{hashes[i], ep.image_sources[i]};
            auto it = um_idx.find(k);
            if (it != um_idx.end()) {
                unique_misses[it->second].slots.push_back(i);
                ++pv.cache_hits;
            } else {
                um_idx[k] = unique_misses.size();
                unique_misses.push_back(UniqueMiss{std::move(k), {i}, nullptr});
            }
        }

        const auto& all_gpus = engine_.weights().gpus();
        const int ng = std::max(1, std::min<int>(4, static_cast<int>(all_gpus.size())));
        const int n_work = static_cast<int>(unique_misses.size());
        const int n_threads = std::min(ng, n_work);
        std::atomic<int> next_item{0};
        std::mutex err_mtx;
        std::exception_ptr first_err;

        auto worker_fn = [&](int worker_rank) {
            const int gpu_id = all_gpus.empty() ? 0 : all_gpus[worker_rank % static_cast<int>(all_gpus.size())];
            std::vector<int> one_gpu = {gpu_id};
            while (true) {
                const int wi = next_item.fetch_add(1, std::memory_order_relaxed);
                if (wi >= n_work) break;
                {
                    std::lock_guard<std::mutex> elk(err_mtx);
                    if (first_err) break;
                }
                try {
                    // Re-check global LRU cache before encoding
                    if (vision_cache_limit_bytes_ > 0) {
                        std::lock_guard<std::mutex> clk(vision_cache_mtx_);
                        auto it = vision_index_.find(unique_misses[wi].key);
                        if (it != vision_index_.end()) {
                            vision_lru_.splice(vision_lru_.begin(), vision_lru_, it->second);
                            unique_misses[wi].encoded = it->second->img;
                            continue;
                        }
                    }
                    std::shared_ptr<const Dsv41EncodedImage> enc;
                    {
                        std::lock_guard<std::mutex> glk(vision_gpu_mtx_[worker_rank & 3]);
                        enc = std::make_shared<Dsv41EncodedImage>(
                            vision_->encode_image(unique_misses[wi].key.src, pol, one_gpu));
                    }
                    unique_misses[wi].encoded = enc;
                    if (vision_cache_limit_bytes_ > 0) {
                        const auto& k = unique_misses[wi].key;
                        const size_t eb = enc->embeds.size() * sizeof(__nv_bfloat16) + k.src.size();
                        if (eb <= vision_cache_limit_bytes_) {
                            std::lock_guard<std::mutex> clk(vision_cache_mtx_);
                            while (vision_cache_bytes_ + eb > vision_cache_limit_bytes_ && !vision_lru_.empty()) {
                                auto& back = vision_lru_.back();
                                vision_cache_bytes_ -= back.bytes;
                                vision_index_.erase(back.key);
                                vision_lru_.pop_back();
                            }
                            auto it = vision_index_.find(k);
                            if (it != vision_index_.end()) {
                                vision_cache_bytes_ -= it->second->bytes;
                                vision_lru_.erase(it->second);
                                vision_index_.erase(it);
                            }
                            vision_lru_.push_front(VisionCacheEntry{k, enc, eb});
                            vision_index_[vision_lru_.front().key] = vision_lru_.begin();
                            vision_cache_bytes_ += eb;
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> elk(err_mtx);
                    if (!first_err) first_err = std::current_exception();
                    break;
                }
            }
        };

        if (n_threads <= 1) {
            worker_fn(0);
        } else {
            std::vector<std::thread> wts;
            wts.reserve(static_cast<size_t>(n_threads));
            for (int w = 0; w < n_threads; ++w) wts.emplace_back(worker_fn, w);
            for (auto& t : wts) t.join();
        }
        if (first_err) std::rethrow_exception(first_err);
        for (const auto& um : unique_misses) {
            ++pv.cache_misses;
            for (size_t idx : um.slots) imgs[idx] = um.encoded;
        }
    }

    if (pv.cache_hits > 0) vision_cache_hits_.fetch_add(static_cast<uint64_t>(pv.cache_hits), std::memory_order_relaxed);
    if (pv.cache_misses > 0) vision_cache_misses_.fetch_add(static_cast<uint64_t>(pv.cache_misses), std::memory_order_relaxed);

    const int32_t img_tid = tok_.image_token_id();
    size_t img_idx = 0;
    size_t total_img_toks = 0;
    size_t total_embed_elems = 0;
    for (const auto& sp : imgs) {
        total_img_toks += static_cast<size_t>(sp->plan.num_tokens());
        total_embed_elems += sp->embeds.size();
    }
    const size_t max_seq = static_cast<size_t>(engine_.options().max_seq_len);
    const size_t est_len = ep.token_ids.size() + total_img_toks - std::min(ep.token_ids.size(), n_imgs);
    if (est_len >= max_seq) {
        throw std::invalid_argument(
            "Prompt with " + std::to_string(n_imgs) + " image(s) expands to " +
            std::to_string(est_len) + " tokens, exceeding max_context " + std::to_string(max_seq));
    }
    pv.expanded_ids.reserve(est_len + 16);
    pv.override_pos.reserve(total_img_toks);
    pv.override_rows.reserve(total_embed_elems);
    for (int32_t tid : ep.token_ids) {
        if (tid != img_tid) {
            pv.expanded_ids.push_back(tid);
            continue;
        }
        if (img_idx >= imgs.size()) throw std::invalid_argument("Image placeholder count mismatch");
        const auto& ei = *imgs[img_idx++];
        const int ntok = ei.plan.num_tokens();
        const int start = static_cast<int>(pv.expanded_ids.size());
        for (int k = 0; k < ntok; ++k) {
            pv.expanded_ids.push_back(img_tid);
            pv.override_pos.push_back(start + k);
        }
        pv.override_rows.insert(pv.override_rows.end(), ei.embeds.begin(), ei.embeds.end());
    }
    pv.visual_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return pv;
}

Dsv41HttpServer::~Dsv41HttpServer() {
    stop();
    stop_batch_loop();
}

void Dsv41HttpServer::stop() {
    stop_requested_.store(true, std::memory_order_release);
    yield_flag_.store(true, std::memory_order_release);
    batch_cv_.notify_all();
    if (svr_) svr_->stop();
}

struct Dsv41HttpServer::BatchJob {
    std::vector<int32_t> prompt_ids;
    std::vector<int> ov_pos;
    std::vector<__nv_bfloat16> ov_rows;
    Dsv41GenParams params;
    std::chrono::steady_clock::time_point enqueued_at;
    std::chrono::steady_clock::time_point decode_start;
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
    Dsv41GenResult res;
    std::string error;
    enum class Phase { Queued, PrefillChunking, Decoding };
    Phase phase = Phase::Queued;
    int slot = -1;
    int32_t cur_tok = -1;
    uint64_t rng = 0;
    int pf_done = 0;
    int pf_orig_hit = 0;
    bool pf_had_l20_only = false;
    std::chrono::steady_clock::time_point pf_start{};
    WorkspaceSymbolMatcher suffix;
    DsmlDraftTracker dsml_tracker;
    const DsmlTrieDrafter* dsml_trie = nullptr;
    bool use_think_budget = false;
    bool think_closed = true;
    int think_tok_count = 0;
    int post_think_tok_count = 0;
    Dsv41LoopGuard loop_guard;
    bool pending_force_think_close = false;
    bool spec_inited = false;
    ConstrainedGrammar::Ptr grammar;
    std::vector<uint32_t> grammar_mask;
    std::vector<uint32_t> grammar_masks_spec;
    bool is_stop(int32_t tok, int32_t eos_id) const {
        if (tok == eos_id) return true;
        for (int32_t st : params.stop_token_ids) if (tok == st) return true;
        return false;
    }
    void finish(const std::string& reason, const std::string& err = "") {
        if (!res.gen_ids.empty() && decode_start.time_since_epoch().count() > 0 && res.decode_ms <= 0.0) {
            res.decode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - decode_start).count();
        }
        res.finish_reason = reason;
        if (!err.empty()) error = err;
        {
            std::lock_guard<std::mutex> lk(mtx);
            done = true;
        }
        cv.notify_all();
    }
};

void Dsv41HttpServer::acquire_exclusive() {
    if (engine_.max_batch_slots() <= 1) return;
    std::unique_lock<std::mutex> lk(batch_mtx_);
    if (!batch_running_) return;
    ++exclusive_waiters_;
    yield_flag_.store(true, std::memory_order_release);
    batch_cv_.notify_all();
    excl_cv_.wait(lk, [&] { return batch_parked_ || !batch_running_; });
}

void Dsv41HttpServer::release_exclusive() {
    if (engine_.max_batch_slots() <= 1) return;
    std::lock_guard<std::mutex> lk(batch_mtx_);
    if (exclusive_waiters_ > 0) --exclusive_waiters_;
    batch_cv_.notify_all();
}

void Dsv41HttpServer::start_batch_loop() {
    if (engine_.max_batch_slots() <= 1) return;
    std::lock_guard<std::mutex> lk(batch_mtx_);
    if (batch_running_) return;
    batch_stop_ = false;
    batch_parked_ = false;
    batch_running_ = true;
    batch_thread_ = std::thread([this]() { batch_loop(); });
}

void Dsv41HttpServer::stop_batch_loop() {
    {
        std::lock_guard<std::mutex> lk(batch_mtx_);
        if (!batch_running_) return;
        batch_stop_ = true;
        yield_flag_.store(true, std::memory_order_release);
    }
    batch_cv_.notify_all();
    if (batch_thread_.joinable()) batch_thread_.join();
    std::lock_guard<std::mutex> lk(batch_mtx_);
    batch_running_ = false;
    batch_parked_ = true;
    excl_cv_.notify_all();
}

void Dsv41HttpServer::batch_loop() {
    const int max_b = engine_.max_batch_slots();
    const int32_t eos_id = tok_.eos_token_id();
    const int32_t think_end_tok = tok_.think_end_id();
    const int vocab = engine_.config().vocab_size;
    const int max_seq = engine_.options().max_seq_len;
    constexpr int kConeBase = 128 + 18 * 127; // 2414 (exact L21..L39 causal cone)
    const int full_pf_chunk = std::max(kConeBase, engine_.options().prefill_chunk);

    int coalesce_us = 2500;
    if (const char* ce = std::getenv("NEFON_DSV41_COALESCE_US"); ce && ce[0] != '\0') {
        coalesce_us = std::clamp(std::atoi(ce), 0, 50000);
    }
    int coalesce_long_us = 30000;
    if (const char* cle = std::getenv("NEFON_DSV41_COALESCE_LONG_US"); cle && cle[0] != '\0') {
        coalesce_long_us = std::clamp(std::atoi(cle), 0, 100000);
    }
    int interleave_chunk = 4096;
    if (const char* ie = std::getenv("NEFON_DSV41_CHUNK_INTERLEAVE"); ie && ie[0] != '\0') {
        interleave_chunk = std::clamp(std::atoi(ie), 256, full_pf_chunk);
    }
    int decode_burst_steps = 28;
    if (const char* db = std::getenv("NEFON_DSV41_DECODE_BURST"); db && db[0] != '\0') {
        decode_burst_steps = std::clamp(std::atoi(db), 1, 64);
    }
    int dec_steps_since_pf = 0;
    uint64_t batch_dec_steps = 0;
    uint64_t batch_prev_cm = 0;
    const char* se_env = std::getenv("NEFON_DSV41_SUFFIX_DRAFT");
    const bool allow_suffix = !(se_env && se_env[0] == '0');

    std::vector<std::shared_ptr<BatchJob>> active(static_cast<size_t>(max_b));
    int active_cnt = 0;

    auto count_phases = [&](int& n_dec, int& n_pf) {
        n_dec = 0; n_pf = 0;
        for (int s = 0; s < max_b; ++s) {
            if (!active[s]) continue;
            if (active[s]->phase == BatchJob::Phase::Decoding) ++n_dec;
            else if (active[s]->phase == BatchJob::Phase::PrefillChunking) ++n_pf;
        }
    };

    auto finish_slot = [&](int s, const std::string& reason, const std::string& err = "", bool save_pc = true) {
        auto job = active[s];
        if (!job) return;
        if (save_pc && err.empty() && !job->res.aborted && job->phase == BatchJob::Phase::Decoding) {
            try { engine_.save_slot_prefix_cache(s); } catch (...) {}
        }
        job->finish(reason, err);
        engine_.set_slot_has_vision(s, false);
        active[s].reset();
        --active_cnt;
        active_batch_.store(active_cnt, std::memory_order_relaxed);
    };

    auto observe_job_dsml = [&](BatchJob& job, int32_t tk) {
        const std::string pc = tok_.decode_token(tk);
        if (job.dsml_trie) {
            job.dsml_trie->observe_piece(job.dsml_tracker, pc);
        } else if (!pc.empty()) {
            job.dsml_tracker.tail_text.append(pc);
            if (job.dsml_tracker.tail_text.size() > 256) {
                job.dsml_tracker.tail_text.erase(0, job.dsml_tracker.tail_text.size() - 128);
            }
            if (job.dsml_tracker.tail_text.find("</｜DSML｜ parameter>") != std::string::npos ||
                job.dsml_tracker.tail_text.find("</｜DSML｜ calls>") != std::string::npos) {
                job.dsml_tracker.in_param_value = false;
                job.dsml_tracker.tail_text.clear();
            } else {
                const size_t p = job.dsml_tracker.tail_text.rfind("<｜DSML｜ parameter");
                if (p != std::string::npos && job.dsml_tracker.tail_text.find('>', p) != std::string::npos) {
                    job.dsml_tracker.in_param_value = true;
                    job.dsml_tracker.tail_text.clear();
                }
            }
        }
    };

    auto init_job_spec = [&](BatchJob& job) {
        if (job.spec_inited) return;
        job.spec_inited = true;
        job.dsml_trie = (job.params.dsml_drafter && job.params.dsml_drafter->enabled())
            ? job.params.dsml_drafter.get() : nullptr;
        job.use_think_budget = (job.params.think_budget_tokens > 0 && job.params.started_in_thinking && think_end_tok >= 0);
        job.think_closed = !job.params.started_in_thinking;
        job.think_tok_count = 0;
        job.post_think_tok_count = 0;
        job.pending_force_think_close = false;
        job.loop_guard.init(job.params.enable_loop_guard && Dsv41LoopGuard::default_enabled(),
                            job.params.started_in_thinking, think_end_tok);
        const bool want_sfx = job.params.use_dspark && engine_.dspark_enabled() && allow_suffix;
        job.suffix.init(job.prompt_ids, want_sfx);
        for (size_t i = 0; i < job.res.gen_ids.size(); ++i) {
            const int32_t tk = job.res.gen_ids[i];
            if (job.loop_guard.enabled()) {
                (void)job.loop_guard.observe(tk, tok_.decode_token(tk));
            }
            if (!job.think_closed) {
                if (tk == think_end_tok) { job.think_closed = true; job.loop_guard.mark_think_closed(); }
                else if (job.use_think_budget) ++job.think_tok_count;
            }
            observe_job_dsml(job, tk);
            if (i + 1 < job.res.gen_ids.size()) job.suffix.push(tk);
        }
    };

    auto classify_lane = [&](const BatchJob& job, size_t uncached) -> int {
        if (job.params.priority_lane == 0) return 0;
        if (job.prompt_ids.size() <= 1024 && job.params.max_tokens <= 64 && !job.params.is_compact) return 0;
        if (job.params.is_compact || uncached > 3072) return 2;
        return 1;
    };

    auto resolve_phase_sampling = [](const BatchJob& job, float& t, float& tp, int& tk, float& mp) {
        t = job.params.temperature;
        tp = job.params.top_p;
        tk = job.params.top_k;
        mp = job.params.min_p;
        if (job.params.creative_post_think && job.think_closed && !job.dsml_tracker.in_calls && !job.params.adaptive_sampling) {
            t = 0.58f; tp = 0.92f; tk = 64; mp = 0.055f;
            return;
        }
        if (!job.params.adaptive_sampling) return;
        if (job.dsml_tracker.in_calls) {
            t = 0.08f; tp = 0.95f; tk = 20; mp = 0.08f;
        } else if (job.params.started_in_thinking && !job.think_closed) {
            t = 0.55f; tp = 0.95f; tk = 64; mp = 0.035f;
        } else {
            t = 0.35f; tp = 0.95f; tk = 50; mp = 0.05f;
        }
    };

    auto transition_to_decoding = [&](int s, const std::vector<float>& logits, bool used_photon) {
        auto& job = active[s];
        if (!job) return;
        job->res.prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - job->pf_start).count();
        job->res.prompt_tokens = static_cast<int>(job->prompt_ids.size());
        job->res.cached_prompt_tokens = job->pf_orig_hit;
        job->res.used_photon = used_photon;
        job->think_closed = !job->params.started_in_thinking;
        if (!job->params.response_format_json.empty() && constrained_grammar_enabled()) {
            try {
                const json rf_holder = {{"response_format", json::parse(job->params.response_format_json)}};
                const auto rf_spec = ResponseFormatSpec::parse(rf_holder);
                if (rf_spec.active()) {
                    auto gv = get_grammar_vocab();
                    if (rf_spec.kind == ResponseFormatSpec::Kind::JsonSchema) {
                        job->grammar = ConstrainedGrammar::json_schema(gv, rf_spec.schema);
                    } else if (rf_spec.kind == ResponseFormatSpec::Kind::JsonObject) {
                        job->grammar = ConstrainedGrammar::json_object(gv);
                    }
                    if (job->grammar) {
                        job->grammar_mask.resize(static_cast<size_t>(job->grammar->mask_words()));
                    }
                }
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[nefon-serve] ConstrainedGrammar init warning (failing open): %s\n", ex.what());
                job->grammar.reset();
            }
        }
        float t0 = 0.0f, tp0 = 0.95f, mp0 = 0.0f; int tk0 = 40;
        resolve_phase_sampling(*job, t0, tp0, tk0, mp0);
        job->rng = 0x9E3779B97F4A7C15ULL;
        if (t0 > 1e-6f || job->params.adaptive_sampling || job->params.creative_post_think) {
            job->rng ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())
                      * 0xBF58476D1CE4E5B9ULL + static_cast<uint64_t>(job->prompt_ids.size()) + static_cast<uint64_t>(s) * 1315423911ULL;
        }
        int32_t tok0 = 0;
        if (job->grammar && job->think_closed && !job->grammar->finished() && !job->grammar->failed()) {
            job->grammar->fill_mask(job->grammar_mask.data());
            tok0 = static_cast<int32_t>(hf::sample_masked_token(
                logits.data(), vocab, job->grammar_mask.data(), t0, tp0, tk0, job->rng));
            if (!job->grammar->accept_token(tok0)) job->grammar.reset();
        } else if (!job->think_closed && job->params.min_think_tokens > 0 && think_end_tok >= 0 && think_end_tok < vocab) {
            std::vector<float> adj = logits;
            adj[think_end_tok] -= 32.0f;
            tok0 = Dsv41Engine::sample_logits(adj.data(), vocab, t0, tp0, tk0, job->rng, mp0);
        } else {
            tok0 = Dsv41Engine::sample_logits(logits.data(), vocab, t0, tp0, tk0, job->rng, mp0);
        }
        if (!job->think_closed && tok0 == eos_id && think_end_tok >= 0) {
            tok0 = think_end_tok;
            job->think_closed = true;
        }
        if (!job->think_closed) {
            if (tok0 == think_end_tok) job->think_closed = true;
            else ++job->think_tok_count;
        }
        job->res.gen_ids.push_back(tok0);
        if (job->params.on_token && !job->params.on_token(tok0)) {
            const bool clean = job->params.clean_stop && job->params.clean_stop->load(std::memory_order_acquire);
            if (!clean) job->res.aborted = true;
            finish_slot(s, clean ? "stop" : "abort", "", clean);
            return;
        }
        if (job->is_stop(tok0, eos_id)) { finish_slot(s, "stop"); return; }
        if (static_cast<int>(job->res.gen_ids.size()) >= job->params.max_tokens) {
            finish_slot(s, "length");
            return;
        }
        job->cur_tok = tok0;
        job->phase = BatchJob::Phase::Decoding;
        job->decode_start = std::chrono::steady_clock::now();
        init_job_spec(*job);
    };

    while (true) {
        std::shared_ptr<BatchJob> solo_job;
        {
            std::unique_lock<std::mutex> lk(batch_mtx_);
            while (active_cnt == 0 && (pending_.empty() || exclusive_waiters_ > 0) && !batch_stop_) {
                batch_parked_ = true;
                busy_.store(false, std::memory_order_relaxed);
                excl_cv_.notify_all();
                batch_cv_.wait(lk, [&] {
                    return batch_stop_ || (!pending_.empty() && exclusive_waiters_ == 0);
                });
                batch_parked_ = false;
            }
            if (batch_stop_ && active_cnt == 0) {
                while (!pending_.empty()) {
                    auto j = pending_.front(); pending_.pop_front();
                    j->res.aborted = true;
                    j->finish("abort", "Server shutting down");
                }
                batch_parked_ = true;
                excl_cv_.notify_all();
                break;
            }

            // Adaptive burst coalescing window when idle: short prompts wait 2.5ms, >=4K forked contexts wait 30ms
            // to absorb concurrent JSON-parse & BPE tokenization jitter across parallel Promise.all(fork/spawn) bursts!
            if (active_cnt == 0 && !pending_.empty() && exclusive_waiters_ == 0 && !batch_stop_ && coalesce_us > 0) {
                const size_t p0_len = pending_.front()->prompt_ids.size();
                const int wait_us = (p0_len >= 4096) ? coalesce_long_us : ((p0_len >= 512) ? std::max(coalesce_us, 15000) : coalesce_us);
                if (wait_us > 0) {
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
                    while (!batch_stop_ && exclusive_waiters_ == 0 && pending_.size() < static_cast<size_t>(max_b)) {
                        const size_t prev_sz = pending_.size();
                        if (std::chrono::steady_clock::now() >= deadline) break;
                        const auto step_wait = (prev_sz == 1)
                            ? std::chrono::duration_cast<std::chrono::microseconds>(deadline - std::chrono::steady_clock::now())
                            : std::chrono::microseconds(std::min(wait_us, 6000));
                        if (step_wait.count() <= 0) break;
                        const bool grew = batch_cv_.wait_for(lk, step_wait, [&] {
                            return batch_stop_ || exclusive_waiters_ > 0 || pending_.size() > prev_sz;
                        });
                        if (!grew) break;
                    }
                }
            }

            // Fast solo path: skip whenever DSpark Tree, Force-Batch, V4/V5 governors, or Constrained JSON are active.
            if (active_cnt == 0 && pending_.size() == 1 && exclusive_waiters_ == 0 && !batch_stop_) {
                const bool tree_on_solo = dspark_tree_enabled_.load(std::memory_order_relaxed);
                static const bool force_batch_solo = !(std::getenv("NEFON_DSV41_ALLOW_SOLO_GEN") && std::getenv("NEFON_DSV41_ALLOW_SOLO_GEN")[0] == '1');
                const auto& cand = pending_.front();
                const bool needs_batch_governor =
                    tree_on_solo ||
                    force_batch_solo ||
                    !cand->ov_pos.empty() ||
                    !cand->params.response_format_json.empty() ||
                    (cand->params.min_think_tokens > 0) ||
                    cand->params.creative_post_think ||
                    (cand->params.started_in_thinking &&
                     (cand->params.reasoning_effort <= 25 || cand->params.reasoning_effort >= 75));
                const size_t pfx = engine_.prefix_match_len(cand->prompt_ids);
                const size_t uncached = (cand->prompt_ids.size() > pfx) ? (cand->prompt_ids.size() - pfx) : 0;
                if (!needs_batch_governor && uncached <= static_cast<size_t>(full_pf_chunk)) {
                    solo_job = std::move(pending_.front());
                    pending_.pop_front();
                    yield_flag_.store(false, std::memory_order_release);
                    busy_.store(true, std::memory_order_relaxed);
                    active_batch_.store(1, std::memory_order_relaxed);
                }
            }
        }

        if (solo_job) {
            try {
                engine_.set_active_slot(0);
                Dsv41GenParams sp = solo_job->params;
                sp.should_yield = &yield_flag_;
                struct OvClear { Dsv41Engine& e; ~OvClear() { e.clear_embed_overrides(); } } ov_clr{engine_};
                if (!solo_job->ov_pos.empty()) {
                    engine_.set_embed_overrides(std::move(solo_job->ov_pos), std::move(solo_job->ov_rows));
                }
                solo_job->res = engine_.generate(solo_job->prompt_ids, sp);
                if (solo_job->res.finish_reason == "yield" && !solo_job->res.gen_ids.empty() && !batch_stop_) {
                    solo_job->slot = 0;
                    solo_job->cur_tok = solo_job->res.gen_ids.back();
                    solo_job->phase = BatchJob::Phase::Decoding;
                    solo_job->decode_start = std::chrono::steady_clock::now();
                    solo_job->rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(
                        std::chrono::steady_clock::now().time_since_epoch().count());
                    init_job_spec(*solo_job);
                    active[0] = solo_job;
                    active_cnt = 1;
                } else {
                    solo_job->finish(solo_job->res.finish_reason);
                    active_batch_.store(0, std::memory_order_relaxed);
                }
            } catch (const std::exception& ex) {
                solo_job->finish("error", ex.what());
                active_batch_.store(0, std::memory_order_relaxed);
            } catch (...) {
                solo_job->finish("error", "Unknown generation error");
                active_batch_.store(0, std::memory_order_relaxed);
            }
            continue;
        }

        // =====================================================================
        // Stage A: Admit pending requests into free KV slots (3-Lane Priority)
        // =====================================================================
        std::vector<int> newly_admitted;
        while (!batch_stop_) {
            int free_s = -1;
            for (int s = 0; s < max_b; ++s) { if (!active[s]) { free_s = s; break; } }
            if (free_s < 0) break;

            std::shared_ptr<BatchJob> next_job;
            {
                std::lock_guard<std::mutex> lk(batch_mtx_);
                if (exclusive_waiters_ > 0 || pending_.empty()) break;
                const auto now = std::chrono::steady_clock::now();
                size_t best_i = 0;
                int best_lane = 99;
                double best_score = -1e18;
                for (size_t i = 0; i < pending_.size(); ++i) {
                    const auto& pj = *pending_[i];
                    const double age_ms = std::chrono::duration<double, std::milli>(now - pj.enqueued_at).count();
                    const size_t pfx = engine_.prefix_match_len(pj.prompt_ids);
                    const size_t uncached = (pj.prompt_ids.size() > pfx) ? (pj.prompt_ids.size() - pfx) : 0;
                    const int lane = classify_lane(pj, uncached);
                    // Anti-starvation: promote Lane 2 after 15s wait
                    const int eff_lane = (lane == 2 && age_ms > 15000.0) ? 1 : lane;
                    const double sc = static_cast<double>(pfx) - static_cast<double>(uncached) * 0.25 + age_ms * 1.0;
                    if (eff_lane < best_lane || (eff_lane == best_lane && sc > best_score)) {
                        best_lane = eff_lane;
                        best_score = sc;
                        best_i = i;
                    }
                }
                next_job = std::move(pending_[best_i]);
                pending_.erase(pending_.begin() + static_cast<ptrdiff_t>(best_i));
                busy_.store(true, std::memory_order_relaxed);
            }

            next_job->slot = free_s;
            next_job->pf_start = std::chrono::steady_clock::now();
            engine_.set_slot_unbound_alpha(free_s, next_job->params.unbound_alpha);
            engine_.set_slot_has_vision(free_s, !next_job->ov_pos.empty());

            // Multimodal jobs use prefill_for_batch_slot directly (handles embed overrides + image spans)
            if (!next_job->ov_pos.empty()) {
                try {
                    std::vector<float> logits;
                    int cached = 0; bool used_photon = false;
                    {
                        struct OvClear { Dsv41Engine& e; ~OvClear() { e.clear_embed_overrides(); } } ov_clr{engine_};
                        engine_.set_embed_overrides(std::move(next_job->ov_pos), std::move(next_job->ov_rows));
                        engine_.prefill_for_batch_slot(free_s, next_job->prompt_ids, next_job->params.harness_prefix_tokens,
                                                       logits, cached, used_photon);
                    }
                    next_job->pf_orig_hit = cached;
                    next_job->pf_done = static_cast<int>(next_job->prompt_ids.size());
                    active[free_s] = std::move(next_job);
                    ++active_cnt;
                    active_batch_.store(active_cnt, std::memory_order_relaxed);
                    transition_to_decoding(free_s, logits, used_photon);
                } catch (const std::exception& ex) {
                    next_job->finish("error", ex.what());
                } catch (...) {
                    next_job->finish("error", "Unknown multimodal prefill error");
                }
                continue;
            }

            // Text job: restore prefix (instant <0.05ms zero-copy COW fork or Radix/Host hit!)
            try {
                std::vector<float> exact_logits;
                const int p_hit = engine_.prepare_slot_prefix_tp4(free_s, next_job->prompt_ids, &exact_logits, -1);
                next_job->pf_orig_hit = p_hit;
                next_job->pf_done = p_hit;
                next_job->phase = BatchJob::Phase::PrefillChunking;
                active[free_s] = std::move(next_job);
                ++active_cnt;
                active_batch_.store(active_cnt, std::memory_order_relaxed);

                if (p_hit == static_cast<int>(active[free_s]->prompt_ids.size()) && !exact_logits.empty()) {
                    // 100% cache hit -> straight to Decoding!
                    transition_to_decoding(free_s, exact_logits, false);
                } else {
                    newly_admitted.push_back(free_s);
                }
            } catch (const std::exception& ex) {
                if (active[free_s]) finish_slot(free_s, "error", ex.what(), false);
                else next_job->finish("error", ex.what());
            } catch (...) {
                if (active[free_s]) finish_slot(free_s, "error", "Unknown prefix restore error", false);
                else next_job->finish("error", "Unknown prefix restore error");
            }
        }

        // =====================================================================
        // Stage B: Singleflight Shared Cold-Prefix Lock (for newly admitted bursts!)
        // If >=2 newly admitted slots share >=512 uncached prefix tokens, prefill ONCE & COW-fork!
        // =====================================================================
        if (newly_admitted.size() >= 2) {
            int leader_s = -1;
            int best_lcp = 0;
            std::vector<int> followers;
            for (size_t i = 0; i < newly_admitted.size(); ++i) {
                const int s0 = newly_admitted[i];
                if (!active[s0] || active[s0]->phase != BatchJob::Phase::PrefillChunking) continue;
                const auto& t0 = active[s0]->prompt_ids;
                const int p0 = active[s0]->pf_done;
                std::vector<int> grp;
                int min_lcp = static_cast<int>(t0.size()) - 1; // keep >= 1 suffix token for clean logits
                for (size_t j = i + 1; j < newly_admitted.size(); ++j) {
                    const int s1 = newly_admitted[j];
                    if (!active[s1] || active[s1]->phase != BatchJob::Phase::PrefillChunking) continue;
                    if (active[s1]->pf_done != p0) continue;
                    const auto& t1 = active[s1]->prompt_ids;
                    const int nlim = std::min(static_cast<int>(t0.size()), static_cast<int>(t1.size())) - 1;
                    int lcp = p0;
                    while (lcp < nlim && t0[lcp] == t1[lcp]) ++lcp;
                    if (lcp - p0 >= 512) {
                        grp.push_back(s1);
                        min_lcp = std::min(min_lcp, lcp);
                    }
                }
                if (!grp.empty() && (min_lcp - p0) > best_lcp) {
                    best_lcp = min_lcp - p0;
                    leader_s = s0;
                    followers = std::move(grp);
                }
            }
            if (leader_s >= 0 && best_lcp >= 512) {
                auto& ljob = *active[leader_s];
                const int target_pos = ljob.pf_done + best_lcp;
                try {
                    // Prefill shared cold prefix ONCE on leader_s (chunked L0..L20 + final L0..L39 so rings are valid!)
                    while (ljob.pf_done < target_pos) {
                        const int rem = target_pos - ljob.pf_done;
                        const bool is_last = (rem <= full_pf_chunk);
                        int take = rem;
                        bool run_l21 = true;
                        if (!is_last) {
                            take = std::min(full_pf_chunk, std::max(1, rem - kConeBase));
                            run_l21 = false;
                        }
                        Dsv41Engine::MultiPrefillReq rq;
                        rq.slot = leader_s;
                        rq.tokens = ljob.prompt_ids.data() + ljob.pf_done;
                        rq.len = take;
                        rq.run_l21_39 = run_l21;
                        engine_.prefill_multi_tp4(&rq, 1);
                        ljob.pf_done += take;
                    }
                    std::vector<float> empty_lg;
                    engine_.finalize_slot_prefill_tp4(leader_s, target_pos, ljob.pf_orig_hit, empty_lg, true, false);
                    // Zero-copy COW fork for every sibling sharing that prefix!
                    for (int fs : followers) {
                        if (!active[fs] || active[fs]->phase != BatchJob::Phase::PrefillChunking) continue;
                        const int new_hit = engine_.prepare_slot_prefix_tp4(fs, active[fs]->prompt_ids, nullptr, target_pos);
                        if (new_hit > active[fs]->pf_done) {
                            active[fs]->pf_done = new_hit;
                            active[fs]->pf_orig_hit = std::max(active[fs]->pf_orig_hit, new_hit);
                        }
                    }
                } catch (const std::exception& ex) {
                    finish_slot(leader_s, "error", ex.what(), false);
                } catch (...) {
                    finish_slot(leader_s, "error", "Unknown singleflight prefix error", false);
                }
            }
        }

        if (active_cnt == 0) continue;

        int n_dec = 0, n_pf = 0;
        count_phases(n_dec, n_pf);

        // =====================================================================
        // Stage C: Super-Batch / Chunked Prefill Tick (3-Lane Priority + Interleave!)
        // =====================================================================
        if (n_pf > 0) {
            // Collect all PrefillChunking slots ordered by lane (Lane 0 -> Lane 1 -> Lane 2)
            struct PfCand { int slot; int lane; int rem; };
            std::vector<PfCand> cands;
            for (int s = 0; s < max_b; ++s) {
                if (!active[s] || active[s]->phase != BatchJob::Phase::PrefillChunking) continue;
                const int rem = static_cast<int>(active[s]->prompt_ids.size()) - active[s]->pf_done;
                const int lane = classify_lane(*active[s], static_cast<size_t>(std::max(0, rem)));
                cands.push_back({s, lane, rem});
            }
            std::stable_sort(cands.begin(), cands.end(), [](const PfCand& a, const PfCand& b) {
                if (a.lane != b.lane) return a.lane < b.lane;
                return a.rem < b.rem;
            });

            // If decoders are active and only heavy Lane 2 / large chunks wait, let decoders run a burst
            // of decode_burst_steps between 4K chunks so ITL P99 stays low and decode stays ~25-40 tok/s!
            const bool urgent_pf = !cands.empty() && (cands[0].lane <= 1 || cands[0].rem <= 256);
            const bool run_pf_now = (n_dec == 0) || urgent_pf || (dec_steps_since_pf >= decode_burst_steps);

            // When n_dec == 0 and >= 2 medium spawns (rem <= kConeBase) are queued, cap tick to ~4500
            // so first spawns get 2x faster TTFT AND incoming Lane 0 session-title preempts 2x faster!
            int tick_budget = (n_dec > 0) ? interleave_chunk : full_pf_chunk;
            if (n_dec == 0 && cands.size() >= 2 && cands[0].lane == 1 && cands[0].rem <= kConeBase && cands[0].rem >= 512) {
                tick_budget = std::min(tick_budget, 4500);
            }

            // Choose requests to pack into ONE prefill_multi_tp4 super-batch
            Dsv41Engine::MultiPrefillReq reqs[Dsv41Engine::kMaxBatchSlots];
            std::vector<float> req_logits[Dsv41Engine::kMaxBatchSlots];
            int req_slots[Dsv41Engine::kMaxBatchSlots] = {};
            int K_pf = 0;
            int M_used = 0;
            bool tick_has_l21 = false;

            // If top-priority candidate is Lane 0 or small interactive Lane 1 (rem <= full_pf_chunk),
            // prefer finishing it immediately (and super-batching same-lane siblings!).
            const int top_lane = cands[0].lane;
            for (const auto& c : cands) {
                if (K_pf >= Dsv41Engine::kMaxBatchSlots) break;
                // Don't mix heavy Lane 2 into an urgent Lane 0 micro-tick
                if (top_lane == 0 && c.lane > 0) break;

                auto& job = *active[c.slot];
                const int rem = c.rem;
                if (rem <= 0) continue;

                // Determine whether this slot can finish in one run_l21_39=true shot or needs an L0..L20 chunk
                int take = 0;
                bool run_l21 = false;

                if (rem <= tick_budget && (M_used + rem <= full_pf_chunk)) {
                    // Fits completely in this tick -> final L0..L39 shot!
                    if (n_dec > 0 && M_used > 0 && M_used + rem > tick_budget) continue;
                    take = rem;
                    run_l21 = true;
                } else if (rem > kConeBase) {
                    // Long cold prefill -> safe L0..L20-only chunk keeping >= kConeBase (2414) for final exact cone!
                    const int max_l20 = rem - kConeBase;
                    const int avail = std::max(0, tick_budget - M_used);
                    if (avail <= 0 && M_used > 0) break;
                    // Share budget evenly among remaining L20-chunkable siblings in this tick
                    int n_sib = 0;
                    for (const auto& cc : cands) {
                        if (cc.rem > kConeBase) ++n_sib;
                    }
                    const int share = (n_sib > 1) ? std::max(256, tick_budget / n_sib) : tick_budget;
                    take = std::min(max_l20, std::max(1, std::min(avail, share)));
                    if (((job.pf_done + take) & 1) != 0 && take > 1) --take;
                    run_l21 = false;
                } else {
                    // rem <= kConeBase (2414), > tick_budget (only happens when n_dec > 0 and rem in (1024..2414])
                    if (M_used > 0) break; // run this single final cone chunk cleanly on its own tick!
                    take = rem;
                    run_l21 = true;
                }

                if (take <= 0) continue;
                // Don't mix L0..L20-only with L21..L39 when n_dec > 0 (keep each interleave tick crisp!)
                if (n_dec > 0 && K_pf > 0 && run_l21 != tick_has_l21) continue;

                reqs[K_pf].slot = c.slot;
                reqs[K_pf].tokens = job.prompt_ids.data() + job.pf_done;
                reqs[K_pf].len = take;
                reqs[K_pf].run_l21_39 = run_l21;
                reqs[K_pf].out_last_logits = run_l21 ? &req_logits[K_pf] : nullptr;
                reqs[K_pf].embed_overrides = nullptr;
                req_slots[K_pf] = c.slot;
                if (run_l21) tick_has_l21 = true;
                M_used += take;
                ++K_pf;

                if (M_used >= tick_budget) break;
            }

            if (run_pf_now && K_pf > 0) {
                dec_steps_since_pf = 0;
                try {
                    engine_.prefill_multi_tp4(reqs, K_pf);
                    for (int i = 0; i < K_pf; ++i) {
                        const int sl = req_slots[i];
                        if (!active[sl]) continue;
                        active[sl]->pf_done += reqs[i].len;
                        if (!reqs[i].run_l21_39) {
                            active[sl]->pf_had_l20_only = true;
                        } else {
                            // Prefill complete -> publish Radix + snapshot & transition to Decoding!
                            const bool pin_r = (active[sl]->params.harness_prefix_tokens >= 256 &&
                                                active[sl]->pf_done <= active[sl]->params.harness_prefix_tokens + 64);
                            engine_.finalize_slot_prefill_tp4(
                                sl, static_cast<int>(active[sl]->prompt_ids.size()),
                                active[sl]->pf_orig_hit, req_logits[i], true, pin_r);
                            transition_to_decoding(sl, req_logits[i], false);
                        }
                    }
                } catch (const std::exception& ex) {
                    for (int i = 0; i < K_pf; ++i) finish_slot(req_slots[i], "error", ex.what(), false);
                } catch (...) {
                    for (int i = 0; i < K_pf; ++i) finish_slot(req_slots[i], "error", "Unknown multi-prefill error", false);
                }
            }
        }

        // =====================================================================
        // Stage D: Ragged Batched Speculative Decode Tick (ALL Decoding slots!)
        // =====================================================================
        int step_slots[Dsv41Engine::kMaxBatchSlots] = {};
        int B = 0;
        for (int s = 0; s < max_b; ++s) {
            if (!active[s]) continue;
            if (batch_stop_) { active[s]->res.aborted = true; finish_slot(s, "abort", "", false); continue; }
            if (active[s]->phase != BatchJob::Phase::Decoding) continue;
            step_slots[B++] = s;
        }
        if (B == 0) continue;

        const bool eng_dspark = engine_.dspark_enabled();
        Dsv41Engine::RaggedSpecSlotIn spec_in[Dsv41Engine::kMaxBatchSlots];
        Dsv41Engine::RaggedSpecSlotOut spec_out[Dsv41Engine::kMaxBatchSlots];
        bool used_suffix_b[Dsv41Engine::kMaxBatchSlots] = {};
        bool used_dsml_b[Dsv41Engine::kMaxBatchSlots] = {};
        bool grammar_spec_b[Dsv41Engine::kMaxBatchSlots] = {};
        int forced_cnt_b[Dsv41Engine::kMaxBatchSlots] = {};
        int ds_indices[Dsv41Engine::kMaxBatchSlots] = {};
        int ds_slots[Dsv41Engine::kMaxBatchSlots] = {};
        int32_t ds_prev[Dsv41Engine::kMaxBatchSlots] = {};
        int n_ds = 0;

        const int base_k_cap = std::min(7, std::max(0, (32 / B) - 1));
        const int widecopy_cap = std::clamp(widecopy_max_k_.load(std::memory_order_relaxed), base_k_cap, Dsv41KvState::kMaxSpecBackup - 1);
        const bool allow_wide_step = (B == 1) && (widecopy_cap > base_k_cap);
        int budget_rem = 32 - B;

        const auto td0 = std::chrono::steady_clock::now();
        for (int b = 0; b < B; ++b) {
            const int s = step_slots[b];
            auto& job = active[s];
            auto& in = spec_in[b];
            in.slot = s;
            in.cur_tok = job->cur_tok;
            resolve_phase_sampling(*job, in.temperature, in.top_p, in.top_k, in.min_p);
            in.suppress_tok = -1;
            in.suppress_bias = 0.0f;
            if (!job->think_closed && job->params.min_think_tokens > 0 &&
                job->think_tok_count < job->params.min_think_tokens &&
                !job->pending_force_think_close && !job->loop_guard.think_loop_triggered() &&
                think_end_tok >= 0) {
                const float frac = static_cast<float>(job->think_tok_count) / static_cast<float>(job->params.min_think_tokens);
                in.suppress_tok = think_end_tok;
                in.suppress_bias = (frac < 0.85f) ? -32.0f : (-30.0f * (1.0f - (frac - 0.85f) / 0.15f) - 2.0f);
            } else if (!job->think_closed && job->params.started_in_thinking &&
                       job->params.reasoning_effort <= 25 && job->params.min_think_tokens == 0 &&
                       job->params.think_budget_tokens > 0 && job->params.think_budget_tokens <= 300 &&
                       job->think_tok_count >= 140 && think_end_tok >= 0) {
                const float ramp = std::min(1.0f, static_cast<float>(job->think_tok_count - 140) / 100.0f);
                in.suppress_tok = think_end_tok;
                in.suppress_bias = 2.0f + 10.0f * ramp;
            } else if (job->think_closed && job->params.started_in_thinking &&
                       (job->params.min_think_tokens > 0 || job->params.reasoning_effort >= 75) &&
                       eos_id >= 0) {
                // Prevent empty EOS right after </think> without forcing 24-tok continuation past short valid answers
                // like "VERDICT: CLEAN" (4 toks), "FINAL: 2.00" (5 toks), or "\boxed{42}" (4 toks)!
                const bool is_vis = engine_.slot_has_vision(s);
                const int eos_grace = (!is_vis && job->params.min_think_tokens > 0 &&
                                       job->params.reasoning_effort >= 100 && job->params.max_tokens >= 2048)
                                      ? 16 : 3;
                if (job->post_think_tok_count < eos_grace) {
                    in.suppress_tok = eos_id;
                    in.suppress_bias = -32.0f;
                }
            }
            in.rng = &job->rng;
            in.drafts.clear();
            in.confs.clear();
            in.tree_parents.clear();
            in.grammar_mask = nullptr;
            in.forced_accept_count = 0;
            in.grammar_mask_stride = 0;
            in.stop_spec_at_tok = (job->grammar && !job->think_closed && think_end_tok >= 0) ? think_end_tok : -1;

            const int rem_toks = std::max(0, job->params.max_tokens - static_cast<int>(job->res.gen_ids.size()));
            const int room_seq = std::max(0, (max_seq - 8) - engine_.slot_pos(s));
            const int max_k_b = std::min({base_k_cap, budget_rem, std::max(0, rem_toks - 1), std::max(0, room_seq - 1)});

            // Active Constrained JSON grammar:
            //   1. GaaD-lite forced-token jump-forward whenever deterministic tokens exist (`fcnt > 0`).
            //   2. Otherwise, Grammar-Validated Speculative Decoding (opt-out NEFON_DSV41_GRAMMAR_SPEC=0):
            //      draft via Suffix/DSpark and clip to the longest grammar-legal prefix with per-position masks!
            if (job->grammar && job->think_closed && !job->grammar->finished() && !job->grammar->failed()) {
                const int g_cap = std::min(6, max_k_b);
                int fcnt = 0;
                while (fcnt < g_cap && !job->grammar->finished() && !job->grammar->failed()) {
                    job->grammar->fill_mask(job->grammar_mask.data());
                    if (job->grammar->can_finish()) break;
                    int64_t forced = -1;
                    if (job->grammar->forced_token_of(job->grammar_mask.data(), forced) != 1) break;
                    const int32_t ft = static_cast<int32_t>(forced);
                    if (ft < 0 || ft == eos_id || job->is_stop(ft, eos_id)) break;
                    if (!job->grammar->accept_token(ft)) { job->grammar.reset(); break; }
                    in.drafts.push_back(ft);
                    in.confs.push_back(1.0f);
                    ++fcnt;
                }
                if (job->grammar && !job->grammar->finished() && !job->grammar->failed()) {
                    static const bool grammar_spec_on = !(std::getenv("NEFON_DSV41_GRAMMAR_SPEC") && std::getenv("NEFON_DSV41_GRAMMAR_SPEC")[0] == '0');
                    if (fcnt == 0 && grammar_spec_on && eng_dspark && job->params.use_dspark && max_k_b > 0) {
                        grammar_spec_b[b] = true;
                        // Fall through to Suffix/DSpark drafting below!
                    } else {
                        job->grammar->fill_mask(job->grammar_mask.data());
                        in.grammar_mask = job->grammar_mask.data();
                        in.grammar_mask_stride = 0;
                        in.forced_accept_count = fcnt;
                        forced_cnt_b[b] = fcnt;
                        budget_rem -= fcnt;
                        continue;
                    }
                } else {
                    continue;
                }
            }
            if (!eng_dspark || !job->params.use_dspark || max_k_b <= 0) continue;

            bool drafted = false;
            if (job->dsml_trie) {
                const int dt_k = job->dsml_trie->draft(job->suffix.hist, job->cur_tok, job->dsml_tracker,
                                                       eos_id, rem_toks, max_k_b, in.drafts, in.confs);
                if (dt_k >= 2 && !in.drafts.empty()) {
                    if (static_cast<int>(in.drafts.size()) > max_k_b) {
                        in.drafts.resize(max_k_b);
                        in.confs.resize(max_k_b);
                    }
                    used_dsml_b[b] = true;
                    drafted = true;
                } else {
                    in.drafts.clear();
                    in.confs.clear();
                }
            }
            if (!drafted) {
                const bool allow_wide_b = allow_wide_step && !grammar_spec_b[b];
                const int sfx_k_cap = allow_wide_b
                    ? std::min({widecopy_cap, Dsv41KvState::kMaxSpecBackup - 1, budget_rem, std::max(0, rem_toks - 1), std::max(0, room_seq - 1)})
                    : max_k_b;
                const int sfx_ml = job->suffix.draft(job->cur_tok, eos_id, std::min(rem_toks, sfx_k_cap), in.drafts, in.confs,
                                                     job->dsml_tracker.in_param_value, allow_wide_b);
                if (sfx_ml > 0 && !in.drafts.empty()) {
                    if (static_cast<int>(in.drafts.size()) > sfx_k_cap) {
                        in.drafts.resize(sfx_k_cap);
                        in.confs.resize(sfx_k_cap);
                    }
                    used_suffix_b[b] = true;
                    drafted = true;
                } else {
                    in.drafts.clear();
                    in.confs.clear();
                }
            }
            if (drafted) {
                budget_rem -= static_cast<int>(in.drafts.size());
            } else {
                ds_indices[n_ds] = b;
                ds_slots[n_ds] = s;
                ds_prev[n_ds] = job->cur_tok;
                ++n_ds;
            }
        }

        const bool use_dspark_tree = dspark_tree_enabled_.load(std::memory_order_relaxed);
        const int t_max_nodes = std::clamp(tree_max_nodes_.load(std::memory_order_relaxed), 3, 8);
        try {
            if (B == 1 && n_ds == 1 && use_dspark_tree && !grammar_spec_b[ds_indices[0]]) {
                const int b = ds_indices[0];
                const int s = step_slots[b];
                auto& job = active[s];
                const int rem_toks = std::max(0, job->params.max_tokens - static_cast<int>(job->res.gen_ids.size()));
                const int room_seq = std::max(0, (max_seq - 8) - engine_.slot_pos(s));
                if (rem_toks >= 6 && room_seq >= 6 && budget_rem >= t_max_nodes - 1) {
                    engine_.dspark_draft_tree_tp4(s, job->cur_tok, t_max_nodes, spec_in[b].drafts, spec_in[b].confs, spec_in[b].tree_parents);
                    budget_rem -= static_cast<int>(spec_in[b].drafts.size());
                    n_ds = 0;
                }
            }
            for (int off = 0; off < n_ds; off += 8) {
                const int nb = std::min(8, n_ds - off);
                std::vector<int32_t> ds_toks[8];
                std::vector<float> ds_confs[8];
                engine_.dspark_draft_batch_tp4(ds_slots + off, ds_prev + off, nb, ds_toks, ds_confs);
                for (int j = 0; j < nb; ++j) {
                    const int b = ds_indices[off + j];
                    const int s = step_slots[b];
                    auto& job = active[s];
                    const int rem_toks = std::max(0, job->params.max_tokens - static_cast<int>(job->res.gen_ids.size()));
                    const int room_seq = std::max(0, (max_seq - 8) - engine_.slot_pos(s));
                    const int max_k_b = std::min({base_k_cap, budget_rem, std::max(0, rem_toks - 1), std::max(0, room_seq - 1)});
                    if (max_k_b > 0 && !ds_toks[j].empty()) {
                        const int take = std::min(max_k_b, static_cast<int>(ds_toks[j].size()));
                        spec_in[b].drafts.assign(ds_toks[j].begin(), ds_toks[j].begin() + take);
                        spec_in[b].confs.assign(ds_confs[j].begin(), ds_confs[j].begin() + take);
                        budget_rem -= take;
                    }
                }
            }

            // Grammar-Validated Speculative Prefix Clipping + Per-Position Masks:
            // Ensures 100% strict JSON Schema / JSON Object validity under full DSpark / Suffix speculation!
            for (int b = 0; b < B; ++b) {
                if (!grammar_spec_b[b]) continue;
                auto& job = active[step_slots[b]];
                if (!job || !job->grammar || job->grammar->finished() || job->grammar->failed()) continue;
                const int mw = job->grammar->mask_words();
                const int k_cand = static_cast<int>(spec_in[b].drafts.size());
                const size_t need_words = static_cast<size_t>(k_cand + 1) * static_cast<size_t>(mw);
                if (job->grammar_masks_spec.size() < need_words) {
                    job->grammar_masks_spec.resize(need_words);
                }
                const int vk = job->grammar->preview_draft_prefix(
                    spec_in[b].drafts.data(), k_cand, job->grammar_masks_spec.data(), k_cand);
                spec_in[b].drafts.resize(static_cast<size_t>(vk));
                spec_in[b].confs.resize(static_cast<size_t>(vk));
                spec_in[b].grammar_mask = job->grammar_masks_spec.data();
                spec_in[b].grammar_mask_stride = mw;
                spec_in[b].forced_accept_count = 0;
            }

            engine_.decode_ragged_spec_tp4(spec_in, B, spec_out);
        } catch (const std::exception& ex) {
            for (int b = 0; b < B; ++b) finish_slot(step_slots[b], "error", ex.what(), false);
            continue;
        } catch (...) {
            for (int b = 0; b < B; ++b) finish_slot(step_slots[b], "error", "Unknown decode error", false);
            continue;
        }
        const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        ++dec_steps_since_pf;
        ++batch_dec_steps;
        static const uint64_t prom_int = []() -> uint64_t {
            if (const char* e = std::getenv("NEFON_DSV41_PROMOTE_INT"); e && e[0] >= '1' && e[0] <= '9')
                return static_cast<uint64_t>(std::max(4, std::atoi(e)));
            return 64ULL;
        }();
        static const uint64_t prom_min_cm = []() -> uint64_t {
            if (const char* e = std::getenv("NEFON_DSV41_PROMOTE_MIN_CM"); e && e[0] >= '0' && e[0] <= '9')
                return static_cast<uint64_t>(std::atoi(e));
            return 512ULL;
        }();
        static const int prom_n = []() -> int {
            if (const char* e = std::getenv("NEFON_DSV41_PROMOTE_N"); e && e[0] >= '1' && e[0] <= '9')
                return std::clamp(std::atoi(e), 1, 16);
            return 2;
        }();
        if ((batch_dec_steps % prom_int) == 0ULL && std::getenv("NEFON_DSV41_NO_PROMOTE") == nullptr) {
            uint64_t vh = 0, lh = 0, cm = 0;
            engine_.get_moe_stats(vh, lh, cm);
            if (cm > batch_prev_cm + prom_min_cm) {
                engine_.promote_hot_experts(prom_n);
            }
            batch_prev_cm = cm;
        }

        for (int b = 0; b < B; ++b) {
            const int s = step_slots[b];
            auto& job = active[s];
            job->res.decode_ms += step_ms;
            ++job->res.decode_steps;
            const int K_b = static_cast<int>(spec_in[b].drafts.size());
            if (K_b > 0) {
                ++job->res.spec_steps;
                job->res.spec_drafted += K_b;
                job->res.spec_accepted += spec_out[b].accepted;
                if (used_dsml_b[b]) {
                    ++job->res.dsml_trie_steps;
                    job->res.dsml_trie_accepted += spec_out[b].accepted;
                }
            }

            if (used_suffix_b[b]) {
                job->suffix.record_outcome(K_b, spec_out[b].accepted, allow_wide_step && !grammar_spec_b[b]);
            } else {
                job->suffix.record_outcome(0, 0, false);
            }
            job->suffix.push(job->cur_tok);

            const int n_em = static_cast<int>(spec_out[b].emitted.size());
            for (int ei = 0; ei < n_em; ++ei) {
                int32_t nxt = spec_out[b].emitted[ei];
                const bool was_think_closed = job->think_closed;
                bool guard_force_stop = false;
                if (job->loop_guard.enabled()) {
                    const auto act = job->loop_guard.observe(nxt, tok_.decode_token(nxt));
                    if (act == Dsv41LoopGuard::Action::ForceCloseThink && think_end_tok >= 0 && !job->think_closed) {
                        job->pending_force_think_close = true;
                        job->res.loop_guard_triggered = true;
                        std::fprintf(stderr, "[nefon-serve] Dsv41LoopGuard: ForceCloseThink at gen_toks=%zu\n",
                                     job->res.gen_ids.size());
                    } else if (act == Dsv41LoopGuard::Action::ForceStop) {
                        guard_force_stop = true;
                        job->res.loop_guard_triggered = true;
                        std::fprintf(stderr, "[nefon-serve] Dsv41LoopGuard: ForceStop (contiguous tail loop) at gen_toks=%zu\n",
                                     job->res.gen_ids.size());
                    }
                }
                if (job->pending_force_think_close && !job->think_closed && ei + 1 == n_em && think_end_tok >= 0) {
                    nxt = think_end_tok;
                    job->think_closed = true;
                    job->pending_force_think_close = false;
                }
                if (job->think_closed) {
                    ++job->post_think_tok_count;
                } else {
                    if (nxt == eos_id && think_end_tok >= 0 &&
                        static_cast<int>(job->res.gen_ids.size()) + 16 < job->params.max_tokens) {
                        // Online Draft-Leak Guard: NEVER allow <eos> inside unclosed <think> (prevents empty answer!)
                        nxt = think_end_tok;
                        job->think_closed = true;
                        job->loop_guard.mark_think_closed();
                        std::fprintf(stderr, "[nefon-serve] ThinkLeakGuard: intercepted EOS inside <think> at gen_toks=%zu -> forced </think>\n",
                                     job->res.gen_ids.size());
                    } else if (nxt == think_end_tok) {
                        job->think_closed = true;
                        job->loop_guard.mark_think_closed();
                    } else {
                        ++job->think_tok_count;
                        if (job->use_think_budget && ei + 1 == n_em && job->think_tok_count >= job->params.think_budget_tokens) {
                            const std::string pc = tok_.decode_token(nxt);
                            const bool boundary = (pc.find('\n') != std::string::npos || pc.find('.') != std::string::npos ||
                                                   job->think_tok_count >= job->params.think_budget_tokens + 32);
                            if (boundary) {
                                nxt = think_end_tok;
                                job->think_closed = true;
                                job->loop_guard.mark_think_closed();
                            }
                        }
                    }
                }
                if (was_think_closed && job->grammar && !job->grammar->finished() && !job->grammar->failed() && ei >= forced_cnt_b[b]) {
                    if (!job->grammar->accept_token(nxt)) job->grammar.reset();
                }
                observe_job_dsml(*job, nxt);
                job->res.gen_ids.push_back(nxt);
                if (ei + 1 < n_em) job->suffix.push(nxt);

                if (job->params.on_token && !job->params.on_token(nxt)) {
                    const bool clean = job->params.clean_stop && job->params.clean_stop->load(std::memory_order_acquire);
                    if (!clean) job->res.aborted = true;
                    finish_slot(s, clean ? "stop" : "abort", "", clean);
                    break;
                }
                if (job->is_stop(nxt, eos_id) || guard_force_stop) { finish_slot(s, "stop"); break; }
                if (static_cast<int>(job->res.gen_ids.size()) >= job->params.max_tokens ||
                    engine_.slot_pos(s) >= max_seq - 8) {
                    finish_slot(s, "length");
                    break;
                }
                job->cur_tok = nxt;
            }
        }
    }
}

Dsv41GenResult Dsv41HttpServer::execute_generation(
    const std::vector<int32_t>& prompt_ids,
    Dsv41GenParams params,
    std::vector<int> ov_pos,
    std::vector<__nv_bfloat16> ov_rows
) {
    queue_depth_.fetch_add(1, std::memory_order_relaxed);
    struct QueueGuard {
        std::atomic<uint64_t>& q;
        ~QueueGuard() { q.fetch_sub(1, std::memory_order_relaxed); }
    } qg{queue_depth_};

    if (engine_.max_batch_slots() > 1) {
        auto job = std::make_shared<BatchJob>();
        job->prompt_ids = prompt_ids;
        job->ov_pos = std::move(ov_pos);
        job->ov_rows = std::move(ov_rows);
        job->params = std::move(params);
        job->enqueued_at = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(batch_mtx_);
            if (batch_running_ && !batch_stop_) {
                pending_.push_back(job);
                yield_flag_.store(true, std::memory_order_release);
                batch_cv_.notify_all();
            } else {
                job->finish("error", "Batch scheduler not running");
                throw std::runtime_error(job->error);
            }
        }
        std::unique_lock<std::mutex> jlk(job->mtx);
        job->cv.wait(jlk, [&] { return job->done; });
        if (!job->error.empty()) throw std::runtime_error(job->error);
        return std::move(job->res);
    }

    acquire_exclusive();
    struct ExclRel { Dsv41HttpServer* s; ~ExclRel() { s->release_exclusive(); } } excl_rel{this};
    std::lock_guard<std::mutex> lk(gen_mtx_);
    busy_.store(true);
    engine_.set_active_slot(0);
    Dsv41GenResult r;
    try {
        if (!ov_pos.empty()) engine_.set_embed_overrides(std::move(ov_pos), std::move(ov_rows));
        r = engine_.generate(prompt_ids, params);
        engine_.clear_embed_overrides();
    } catch (...) {
        engine_.clear_embed_overrides();
        busy_.store(false);
        throw;
    }
    busy_.store(false);
    return r;
}

void Dsv41HttpServer::run() {
    svr_->set_read_timeout(600, 0);
    svr_->set_write_timeout(600, 0);
    svr_->set_keep_alive_timeout(30);
    svr_->set_payload_max_length(256ULL * 1024ULL * 1024ULL);

    std::string required_api_key;
    if (const char* ak = std::getenv("NEFON_API_KEY"); ak && ak[0] != 0) {
        required_api_key = trim_ws(ak);
    }

    svr_->set_pre_routing_handler([required_api_key](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        const std::string req_hdrs = req.has_header("Access-Control-Request-Headers")
            ? req.get_header_value("Access-Control-Request-Headers")
            : "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, x-nefon-unbound, x-deepseek-harness-user-id, x-deepseek-harness-session-id, x-deepseek-harness-parent-session-id, x-deepseek-harness-compact, x-deepseek-harness-priority, x-deepseek-harness-think-budget";
        res.set_header("Access-Control-Allow-Headers", req_hdrs);
        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!required_api_key.empty() && req.path != "/health" && req.path != "/" && req.path != "/ui") {
            const std::string got = extract_api_key(req);
            if (!const_time_eq(got, required_api_key)) {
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
    http_common::register_queue_and_logs_endpoints(
        *svr_, queue_depth_, log_ring_,
        [this]() { return busy_.load(std::memory_order_relaxed); });
    http_common::register_tokenize_endpoints(*svr_, tok_);

    svr_->Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        const auto& gpus = engine_.weights().gpus();
        size_t sum_free = 0, sum_tot = 0;
        json gpu_arr = json::array();
        for (int gid : gpus) {
            size_t fb = 0, tb = 0;
            if (cudaSetDevice(gid) == cudaSuccess && cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                sum_free += fb;
                sum_tot += tb;
                gpu_arr.push_back({
                    {"id", gid},
                    {"used_mib", std::round((tb - fb) / 104857.6) / 10.0},
                    {"total_mib", std::round(tb / 104857.6) / 10.0}
                });
            }
        }
        if (!gpus.empty()) (void)cudaSetDevice(gpus[0]);
        const bool tree_on = dspark_tree_enabled_.load(std::memory_order_relaxed);
        const char* drafter_name = engine_.dspark_enabled() ? (tree_on ? "dspark-tree" : "dspark") : "none";
        const auto sc = engine_.sidecar_status();
        const std::string vov = (vision_ && vision_->loaded()) ? vision_->overlay_path() : std::string();
        uint64_t vh = 0, lh = 0, cm = 0;
        engine_.get_moe_stats(vh, lh, cm);
        const uint64_t moe_tot = vh + lh + cm;
        const double moe_hit_rate = (moe_tot > 0) ? (static_cast<double>(vh + lh) / static_cast<double>(moe_tot)) : 1.0;
        const uint64_t t_reqs = total_requests_.load(std::memory_order_relaxed);
        const uint64_t t_pt = total_prompt_tokens_.load(std::memory_order_relaxed);
        const uint64_t t_ct = total_cached_tokens_.load(std::memory_order_relaxed);
        const uint64_t t_ot = total_output_tokens_.load(std::memory_order_relaxed);
        const uint64_t t_dt = total_decode_tokens_.load(std::memory_order_relaxed);
        const uint64_t t_ss = total_spec_steps_.load(std::memory_order_relaxed);
        const uint64_t t_sa = total_spec_accepted_.load(std::memory_order_relaxed);
        const double t_pre_s = total_prefill_us_.load(std::memory_order_relaxed) / 1e6;
        const double t_dec_s = total_decode_us_.load(std::memory_order_relaxed) / 1e6;
        const uint64_t t_new_pre = (t_pt > t_ct) ? (t_pt - t_ct) : 0;
        const double avg_pre_tps = (t_pre_s > 0.0 && t_new_pre > 0) ? (double(t_new_pre) / t_pre_s) : 0.0;
        const double avg_dec_tps = (t_dec_s > 0.0 && t_dt > 0) ? (double(t_dt) / t_dec_s) : 0.0;
        const double hit_pct = (t_pt > 0) ? (100.0 * double(t_ct) / double(t_pt)) : 0.0;
        const double spec_avg = (t_ss > 0) ? (double(t_sa) / double(t_ss)) : 0.0;
        const size_t pc_entries = engine_.prefix_cache_entries();
        const size_t pc_bytes = engine_.prefix_cache_bytes();
        const size_t pc_limit = engine_.prefix_cache_limit_bytes();
        const size_t pc_used_mib = pc_bytes / (1024ULL * 1024ULL);
        const size_t pc_lim_mib = pc_limit / (1024ULL * 1024ULL);
        const json med_j = telemetry_.medians_json();
        json j = {
            {"engine", "nefon-dsv41"},
            {"version", NEFON_VERSION},
            {"backend", "cuda"},
            {"model_id", cfg_.model_id},
            {"kv_cache", engine_.paged_kv_enabled() ? "paged-fp4-dsa-tp4" : "fp4-dsa-tp4"},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"active_batch", active_batch_.load(std::memory_order_relaxed)},
            {"drafter", drafter_name},
            {"photon_enabled", engine_.options().enable_photon},
            {"vision_enabled", vision_available_},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", busy_.load(std::memory_order_relaxed)},
            {"queue_depth", queue_depth_.load(std::memory_order_relaxed)},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"vram", {
                {"used_mib", std::round((sum_tot - sum_free) / 104857.6) / 10.0},
                {"total_mib", std::round(sum_tot / 104857.6) / 10.0},
                {"gpus", std::move(gpu_arr)}
            }},
            {"context", {
                {"seq_len", engine_.slot_pos(engine_.active_slot())},
                {"max_context", engine_.options().max_seq_len}
            }},
            {"prefix_ring", {
                {"enabled", pc_limit > 0},
                {"kv_live", pc_used_mib},
                {"kv_slots", std::max<size_t>(1, pc_lim_mib)},
                {"spill_enabled", !engine_.options().session_file.empty()},
                {"l3_hits", engine_.prefix_cache_pinned()},
                {"spill_mib", std::round(pc_bytes / 104857.6) / 10.0},
                {"entries", pc_entries},
                {"pinned", engine_.prefix_cache_pinned()},
                {"used_mib", std::round(pc_bytes / 104857.6) / 10.0},
                {"limit_mib", std::round(pc_limit / 104857.6) / 10.0}
            }},
            {"moe_cache", {
                {"vram_hit_rate", moe_hit_rate},
                {"vram_slots", engine_.weights().vram_expert_count()},
                {"total_experts", engine_.weights().vram_expert_count() + engine_.weights().host_expert_count()},
                {"vram_mib", std::round(double(engine_.weights().total_vram_used_bytes()) / 104857.6) / 10.0}
            }},
            {"sidecars", {
                {"epoch", sc.epoch},
                {"core_path", sc.core_path},
                {"unbound_path", sc.unbound_path},
                {"vision_overlay_path", vov},
                {"core_ffn_layers", sc.core_ffn_layers}
            }},
            {"moe", {
                {"vram_hits", vh},
                {"lru_hits", lh},
                {"cold_misses", cm}
            }},
            {"current_session", {
                {"session_id", "default"},
                {"requests", t_reqs},
                {"prompt_tokens", t_pt},
                {"prefix_hit_tokens", t_ct},
                {"new_prefill_tokens", t_new_pre},
                {"output_tokens", t_ot},
                {"prefill_s", t_pre_s},
                {"decode_s", t_dec_s},
                {"avg_prefill_tps", avg_pre_tps},
                {"avg_decode_tps", avg_dec_tps},
                {"decode_tps_p50", med_j.value("decode_tps_p50", 0.0)},
                {"prefill_tps_p50", med_j.value("prefill_tps_p50", 0.0)},
                {"hit_pct", hit_pct},
                {"spec_steps", t_ss},
                {"spec_accepted", t_sa},
                {"spec_avg", spec_avg}
            }},
            {"totals", {
                {"requests", t_reqs},
                {"completed", total_completed_.load(std::memory_order_relaxed)},
                {"errors", total_errors_.load(std::memory_order_relaxed)},
                {"prompt_tokens", t_pt},
                {"prefix_hit_tokens", t_ct},
                {"prefix_prompt_tokens_total", prefix_telemetry_.prefix_prompt_tokens_total.load(std::memory_order_relaxed)},
                {"prefix_hit_tokens_total", prefix_telemetry_.prefix_hit_tokens_total.load(std::memory_order_relaxed)},
                {"prefix_full_hits", prefix_telemetry_.prefix_full_hits.load(std::memory_order_relaxed)},
                {"prefix_cold", prefix_telemetry_.prefix_cold.load(std::memory_order_relaxed)},
                {"prefix_mismatch_early", prefix_telemetry_.prefix_mismatch_early.load(std::memory_order_relaxed)},
                {"prefix_mismatch_late", prefix_telemetry_.prefix_mismatch_late.load(std::memory_order_relaxed)},
                {"prefix_hit_ratio", prefix_telemetry_.ratio()},
                {"output_tokens", t_ot},
                {"decode_tokens", t_dt},
                {"prefill_s", t_pre_s},
                {"decode_s", t_dec_s},
                {"spec_steps", t_ss},
                {"spec_accepted", t_sa}
            }},
            {"active", telemetry_.active_json()},
            {"recent", telemetry_.recent_json()},
            {"history_buckets", telemetry_.history_buckets_json()},
            {"medians", med_j},
            {"context_buckets", telemetry_.context_buckets_json()}
        };
        res.set_content(safe_dump(j), "application/json");
    });

    svr_->Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        size_t free_b = 0, tot_b = 0;
        if (!engine_.weights().gpus().empty()) {
            (void)cudaSetDevice(engine_.weights().gpus()[0]);
            (void)cudaMemGetInfo(&free_b, &tot_b);
        }
        json feats = json::array({
            "prefix_ring_capture", "prefix_cache", "session_resume", "guest", "cancel",
            "dsml_tools", "thinking", "anthropic_messages", "causal_cone", "quest_dsa"
        });
        if (engine_.weights().is_tp()) feats.push_back("tp4");
        if (engine_.options().enable_dspark && engine_.weights().num_mtp_layers() == 3) feats.push_back("dspark_mtp");
        if (vision_available_) feats.push_back("vision_tower");
        if (engine_.max_batch_slots() > 1) feats.push_back("continuous_batching");
        if (engine_.paged_kv_enabled()) { feats.push_back("paged_fp4_kv"); feats.push_back("cow_fork"); }
        feats.push_back("dsml_trie_drafter");
        feats.push_back("streaming_tool_calls");
        if (vision_available_) feats.push_back("parallel_4gpu_vision");
        json j = {
            {"status", "ok"},
            {"engine", "nefon-dsv41"},
            {"model", cfg_.model_id},
            {"model_id", cfg_.model_id},
            {"arch", "deepseek_v41"},
            {"max_model_len", engine_.options().max_seq_len},
            {"tp_ranks", engine_.weights().is_tp() ? 4 : 1},
            {"features", feats},
            {"busy", busy_.load()},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"active_batch", active_batch_.load()},
            {"prefill_chunk", engine_.options().prefill_chunk},
            {"vision_enabled", vision_available_},
            {"vision_max_attachments", cfg_.vision_max_attachments},
            {"vision_cache_hits", vision_cache_hits_.load()},
            {"vision_cache_misses", vision_cache_misses_.load()},
            {"prefix_cache_entries", engine_.prefix_cache_entries()},
            {"prefix_cache_pinned", engine_.prefix_cache_pinned()},
            {"prefix_cache_mib", std::round(engine_.prefix_cache_bytes() / (1024.0 * 1024.0) * 10.0) / 10.0},
            {"prefix_cache_limit_mib", std::round(engine_.prefix_cache_limit_bytes() / (1024.0 * 1024.0) * 10.0) / 10.0},
            {"session_resume", !engine_.options().session_file.empty()},
            {"vram_used_gib", tot_b ? (std::round((tot_b - free_b) / 10737418.24) / 100.0) : 0.0},
            {"requests", total_requests_.load()},
            {"prompt_tokens", total_prompt_tokens_.load()},
            {"cached_prompt_tokens", total_cached_tokens_.load()},
            {"output_tokens", total_output_tokens_.load()}
        };
        res.set_content(safe_dump(j), "application/json");
    });

    svr_->Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
        uint64_t vh = 0, lh = 0, cm = 0;
        engine_.get_moe_stats(vh, lh, cm);
        std::string txt;
        txt += "nefon_dsv41_requests_total " + std::to_string(total_requests_.load()) + "\n";
        txt += "nefon_dsv41_prompt_tokens_total " + std::to_string(total_prompt_tokens_.load()) + "\n";
        txt += "nefon_dsv41_cached_prompt_tokens_total " + std::to_string(total_cached_tokens_.load()) + "\n";
        txt += "nefon_dsv41_output_tokens_total " + std::to_string(total_output_tokens_.load()) + "\n";
        txt += "nefon_dsv41_spec_steps_total " + std::to_string(total_spec_steps_.load()) + "\n";
        txt += "nefon_dsv41_spec_accepted_total " + std::to_string(total_spec_accepted_.load()) + "\n";
        txt += "nefon_dsv41_prefix_cache_bytes " + std::to_string(engine_.prefix_cache_bytes()) + "\n";
        txt += "nefon_dsv41_prefix_cache_entries " + std::to_string(engine_.prefix_cache_entries()) + "\n";
        txt += "nefon_dsv41_prefix_cache_pinned " + std::to_string(engine_.prefix_cache_pinned()) + "\n";
        txt += "nefon_dsv41_vision_cache_hits_total " + std::to_string(vision_cache_hits_.load()) + "\n";
        txt += "nefon_dsv41_vision_cache_misses_total " + std::to_string(vision_cache_misses_.load()) + "\n";
        txt += "nefon_dsv41_moe_static_hits_total " + std::to_string(vh) + "\n";
        txt += "nefon_dsv41_moe_lru_hits_total " + std::to_string(lh) + "\n";
        txt += "nefon_dsv41_moe_cold_misses_total " + std::to_string(cm) + "\n";
        txt += "nefon_dsv41_errors_total " + std::to_string(total_errors_.load()) + "\n";
        txt += "nefon_dsv41_prefix_full_hits_total " + std::to_string(prefix_telemetry_.prefix_full_hits.load()) + "\n";
        txt += "nefon_dsv41_prefix_cold_total " + std::to_string(prefix_telemetry_.prefix_cold.load()) + "\n";
        txt += "nefon_dsv41_prefix_mismatch_early_total " + std::to_string(prefix_telemetry_.prefix_mismatch_early.load()) + "\n";
        txt += "nefon_dsv41_prefix_mismatch_late_total " + std::to_string(prefix_telemetry_.prefix_mismatch_late.load()) + "\n";
        txt += "nefon_dsv41_prefix_hit_ratio " + std::to_string(prefix_telemetry_.ratio()) + "\n";
        res.set_content(txt, "text/plain; version=0.0.4");
    });

    // Optional startup auto-load of Core V3 / Unbound / Vision overlay sidecars via env vars
    {
        const char* env_core = std::getenv("NEFON_DSV41_CORE_SIDECAR");
        const char* env_ub   = std::getenv("NEFON_DSV41_UNBOUND_SIDECAR");
        const char* env_vis  = std::getenv("NEFON_DSV41_VISION_OVERLAY");
        const bool has_c = (env_core && env_core[0] != 0);
        const bool has_u = (env_ub   && env_ub[0] != 0);
        if ((has_c || has_u) && engine_.weights().is_tp()) {
            try {
                engine_.reload_sidecar_tp4(has_c, has_c ? env_core : "", has_u, has_u ? env_ub : "");
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[nefon-serve] Startup sidecar load failed: %s\n", ex.what());
            }
        }
        if (env_vis && env_vis[0] != 0 && vision_available_) {
            try {
                std::lock_guard<std::mutex> ilk(vision_init_mtx_);
                if (!vision_) { vision_ = std::make_unique<Dsv41VisionEncoder>(); vision_->load(cfg_.model_dir); }
                vision_->set_overlay(env_vis);
                engine_.set_vision_overlay_path(env_vis);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[nefon-serve] Startup vision overlay load failed: %s\n", ex.what());
            }
        }
    }

    svr_->Get("/admin/sidecar_status", [&](const httplib::Request&, httplib::Response& res) {
        const auto st = engine_.sidecar_status();
        const std::string vov = (vision_ && vision_->loaded()) ? vision_->overlay_path() : std::string();
        res.set_content(safe_dump({
            {"ok", true},
            {"epoch", st.epoch},
            {"core_path", st.core_path},
            {"unbound_path", st.unbound_path},
            {"vision_overlay_path", vov},
            {"core_ffn_layers", st.core_ffn_layers},
            {"core_bias_layers", st.core_bias_layers},
            {"unbound_ffn_layers", st.unbound_ffn_layers},
            {"unbound_proj_layers", st.unbound_proj_layers}
        }), "application/json");
    });

    svr_->Post("/admin/tune_perf", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = req.body.empty() ? json::object() : json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON body\"}}", "application/json");
            return;
        }
        acquire_exclusive();
        try {
            if (body.contains("dspark_tree") && body["dspark_tree"].is_boolean()) {
                dspark_tree_enabled_.store(body["dspark_tree"].get<bool>(), std::memory_order_relaxed);
            }
            if (body.contains("tree_max_nodes") && body["tree_max_nodes"].is_number_integer()) {
                tree_max_nodes_.store(std::clamp(body["tree_max_nodes"].get<int>(), 3, 8), std::memory_order_relaxed);
            }
            if (body.contains("dspark_conf_th") && body["dspark_conf_th"].is_number()) {
                engine_.set_dspark_conf_threshold(std::clamp(body["dspark_conf_th"].get<float>(), 0.05f, 0.95f));
            }
            if (body.contains("dspark_cum_th") && body["dspark_cum_th"].is_number()) {
                engine_.set_dspark_cum_threshold(std::clamp(body["dspark_cum_th"].get<float>(), 0.0f, 1.0f));
            }
            if (body.contains("moe_tail_skip") || body.contains("moe_min_keep")) {
                const float f = body.contains("moe_tail_skip") && body["moe_tail_skip"].is_number()
                    ? body["moe_tail_skip"].get<float>() : engine_.moe_tail_skip_frac();
                const int mk = body.contains("moe_min_keep") && body["moe_min_keep"].is_number_integer()
                    ? body["moe_min_keep"].get<int>() : engine_.moe_tail_min_keep();
                engine_.set_moe_tail_skip(f, mk);
                engine_.clear_prefix_cache();
            }
            if (body.contains("ar_bf16") && body["ar_bf16"].is_boolean()) {
                engine_.set_tp4_ar_bf16(body["ar_bf16"].get<bool>());
            }
            if (body.contains("ar_int16") && body["ar_int16"].is_boolean()) {
                engine_.set_tp4_ar_int16(body["ar_int16"].get<bool>());
            }
            if (body.contains("ghost_cold") && body["ghost_cold"].is_number_integer()) {
                engine_.set_ghost_cold_mode(std::clamp(body["ghost_cold"].get<int>(), -1, 1));
            }
            if (body.contains("cpu_cold_ratio") && body["cpu_cold_ratio"].is_number()) {
                engine_.set_cpu_cold_ratio(std::clamp(body["cpu_cold_ratio"].get<float>(), -1.0f, 4.0f));
            }
            if (body.contains("cpu_cold_max_m") && body["cpu_cold_max_m"].is_number_integer()) {
                engine_.set_cpu_cold_max_m(std::clamp(body["cpu_cold_max_m"].get<int>(), -1, 8));
            }
            if (body.contains("cpu_cold_min_gpu") && body["cpu_cold_min_gpu"].is_number_integer()) {
                engine_.set_cpu_cold_min_gpu(std::clamp(body["cpu_cold_min_gpu"].get<int>(), -1, 16));
            }
            if (body.contains("cpu_cold_credit") && body["cpu_cold_credit"].is_number()) {
                engine_.set_cpu_cold_credit(std::clamp(body["cpu_cold_credit"].get<float>(), -1.0f, 1.0f));
            }
            if (body.contains("pf_cpu_max_t") && body["pf_cpu_max_t"].is_number_integer()) {
                engine_.set_pf_cpu_max_t(std::clamp(body["pf_cpu_max_t"].get<int>(), -1, 8192));
            }
            if (body.contains("pf_cpu_max_m") && body["pf_cpu_max_m"].is_number_integer()) {
                engine_.set_pf_cpu_max_m(std::clamp(body["pf_cpu_max_m"].get<int>(), -1, 8));
            }
            if (body.contains("pf_cpu_ratio") && body["pf_cpu_ratio"].is_number()) {
                engine_.set_pf_cpu_ratio(std::clamp(body["pf_cpu_ratio"].get<float>(), -1.0f, 4.0f));
            }
            if (body.contains("widecopy_max_k") && body["widecopy_max_k"].is_number_integer()) {
                widecopy_max_k_.store(std::clamp(body["widecopy_max_k"].get<int>(), 7, Dsv41KvState::kMaxSpecBackup - 1), std::memory_order_relaxed);
            }
            if (body.contains("clear_prefix_cache") && body["clear_prefix_cache"].is_boolean() && body["clear_prefix_cache"].get<bool>()) {
                engine_.clear_prefix_cache();
            }
        } catch (const std::exception& ex) {
            release_exclusive();
            res.status = 400;
            res.set_content(safe_dump({{"ok", false}, {"error", ex.what()}}), "application/json");
            return;
        }
        release_exclusive();
        res.set_content(safe_dump({
            {"ok", true},
            {"dspark_tree", dspark_tree_enabled_.load(std::memory_order_relaxed)},
            {"tree_max_nodes", tree_max_nodes_.load(std::memory_order_relaxed)},
            {"dspark_conf_th", engine_.options().dspark_conf_threshold},
            {"dspark_cum_th", engine_.dspark_cum_threshold()},
            {"moe_tail_skip", engine_.moe_tail_skip_frac()},
            {"moe_min_keep", engine_.moe_tail_min_keep()},
            {"ar_bf16", engine_.tp4_ar_bf16()},
            {"ar_int16", engine_.tp4_ar_int16()},
            {"ghost_cold", engine_.ghost_cold_mode()},
            {"cpu_cold_ratio", engine_.cpu_cold_ratio()},
            {"cpu_cold_max_m", engine_.cpu_cold_max_m()},
            {"cpu_cold_min_gpu", engine_.cpu_cold_min_gpu()},
            {"cpu_cold_credit", engine_.cpu_cold_credit()},
            {"pf_cpu_max_t", engine_.pf_cpu_max_t()},
            {"pf_cpu_max_m", engine_.pf_cpu_max_m()},
            {"pf_cpu_ratio", engine_.pf_cpu_ratio()},
            {"widecopy_max_k", widecopy_max_k_.load(std::memory_order_relaxed)}
        }), "application/json");
    });

    svr_->Post("/admin/reload_sidecar", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = req.body.empty() ? json::object() : json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON body\"}}", "application/json");
            return;
        }
        const bool upd_core = body.contains("core_path");
        const bool upd_ub   = body.contains("unbound_path");
        const bool upd_vis  = body.contains("vision_overlay_path");
        const std::string cpath = (upd_core && body["core_path"].is_string()) ? body["core_path"].get<std::string>() : "";
        const std::string upath = (upd_ub   && body["unbound_path"].is_string()) ? body["unbound_path"].get<std::string>() : "";
        const std::string vpath = (upd_vis  && body["vision_overlay_path"].is_string()) ? body["vision_overlay_path"].get<std::string>() : "";
        const auto t0 = std::chrono::steady_clock::now();
        acquire_exclusive();
        try {
            if (upd_core || upd_ub) {
                engine_.reload_sidecar_tp4(upd_core, cpath, upd_ub, upath);
            }
            if (upd_vis) {
                if (!vision_available_) throw std::runtime_error("Vision encoder not available");
                {
                    std::lock_guard<std::mutex> ilk(vision_init_mtx_);
                    if (!vision_) { vision_ = std::make_unique<Dsv41VisionEncoder>(); vision_->load(cfg_.model_dir); }
                    if (vpath.empty()) vision_->clear_overlay();
                    else vision_->set_overlay(vpath);
                    engine_.set_vision_overlay_path(vpath);
                }
                {
                    std::lock_guard<std::mutex> lk(vision_cache_mtx_);
                    vision_lru_.clear();
                    vision_index_.clear();
                    vision_cache_bytes_ = 0;
                }
                engine_.clear_prefix_cache();
            }
        } catch (const std::exception& ex) {
            release_exclusive();
            res.status = 400;
            res.set_content(safe_dump({{"ok", false}, {"error", ex.what()}}), "application/json");
            return;
        }
        release_exclusive();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const auto st = engine_.sidecar_status();
        const std::string vov = (vision_ && vision_->loaded()) ? vision_->overlay_path() : std::string();
        res.set_content(safe_dump({
            {"ok", true},
            {"elapsed_ms", ms},
            {"epoch", st.epoch},
            {"core_path", st.core_path},
            {"unbound_path", st.unbound_path},
            {"vision_overlay_path", vov},
            {"core_ffn_layers", st.core_ffn_layers},
            {"core_bias_layers", st.core_bias_layers},
            {"unbound_ffn_layers", st.unbound_ffn_layers},
            {"unbound_proj_layers", st.unbound_proj_layers}
        }), "application/json");
    });

    svr_->Post("/admin/extract_activations", [&](const httplib::Request& req, httplib::Response& res) {
        ojson body;
        try {
            body = ojson::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON body\"}}", "application/json");
            return;
        }
        if (!body.contains("items") || !body["items"].is_array() || body["items"].empty()) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"items array required\"}}", "application/json");
            return;
        }
        std::vector<int> layers;
        if (body.contains("layers") && body["layers"].is_array()) {
            for (const auto& lv : body["layers"]) if (lv.is_number_integer()) layers.push_back(lv.get<int>());
        }
        const bool want_hist = body.value("collect_moe_hist", false);
        const float ub_alpha = body.contains("unbound_alpha") && body["unbound_alpha"].is_number()
            ? std::clamp(body["unbound_alpha"].get<float>(), 0.0f, 2.0f) : 0.0f;
        const std::string out_bin = body.value("out_bin_path", std::string());
        std::vector<std::vector<int32_t>> tok_list;
        tok_list.reserve(body["items"].size());
        try {
            for (const auto& it : body["items"]) {
                bool in_th = true; int eff = 75;
                ojson req_obj = it;
                if (!req_obj.contains("model")) req_obj["model"] = cfg_.model_id;
                auto ep = encode_openai_request(tok_, req_obj, in_th, eff);
                tok_list.push_back(std::move(ep.token_ids));
            }
        } catch (const std::exception& ex) {
            res.status = 400;
            res.set_content(safe_dump({{"ok", false}, {"error", ex.what()}}), "application/json");
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int H = engine_.config().hidden_size;
        const int nl = engine_.config().num_hidden_layers;
        const int E = engine_.config().n_routed_experts;
        std::vector<float> flat_h;
        if (!layers.empty()) flat_h.reserve(tok_list.size() * layers.size() * static_cast<size_t>(H));
        std::vector<std::vector<uint64_t>> total_hist;
        if (want_hist) total_hist.assign(nl, std::vector<uint64_t>(E, 0));
        acquire_exclusive();
        try {
            for (size_t i = 0; i < tok_list.size(); ++i) {
                std::vector<std::vector<float>> mh;
                std::vector<std::vector<uint32_t>> hst;
                engine_.extract_last_layer_states_tp4(tok_list[i], layers, mh, want_hist ? &hst : nullptr, ub_alpha);
                for (const auto& v : mh) flat_h.insert(flat_h.end(), v.begin(), v.end());
                if (want_hist) {
                    for (int li = 0; li < nl; ++li)
                        for (int e = 0; e < E; ++e) total_hist[li][e] += hst[li][e];
                }
            }
        } catch (const std::exception& ex) {
            release_exclusive();
            res.status = 500;
            res.set_content(safe_dump({{"ok", false}, {"error", ex.what()}}), "application/json");
            return;
        }
        release_exclusive();
        if (!out_bin.empty() && !flat_h.empty()) {
            std::ofstream ofs(out_bin, std::ios::binary);
            if (!ofs) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"error\":\"cannot open out_bin_path\"}", "application/json");
                return;
            }
            ofs.write(reinterpret_cast<const char*>(flat_h.data()), static_cast<std::streamsize>(flat_h.size() * sizeof(float)));
        }
        json out = {
            {"ok", true},
            {"n_items", tok_list.size()},
            {"layers", layers},
            {"hidden_size", H},
            {"out_bin_path", out_bin},
            {"elapsed_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()}
        };
        if (want_hist) out["moe_hist"] = total_hist;
        res.set_content(safe_dump(out), "application/json");
    });

    auto parse_unbound_alpha = [](const httplib::Request& req, const ojson& body, const std::string& model_name) -> float {
        float a = 0.0f;
        if (model_name.size() >= 8 && model_name.compare(model_name.size() - 8, 8, "-unbound") == 0) {
            a = 1.0f;
        }
        if (body.contains("uncensored") && body["uncensored"].is_boolean()) {
            a = body["uncensored"].get<bool>() ? 1.0f : 0.0f;
        }
        if (body.contains("unbound_alpha") && body["unbound_alpha"].is_number()) {
            a = body["unbound_alpha"].get<float>();
        }
        if (req.has_header("x-nefon-unbound")) {
            const std::string hv = trim_ws(req.get_header_value("x-nefon-unbound"));
            if (hv == "true" || hv == "TRUE" || hv == "on" || hv == "ON") a = 1.0f;
            else if (hv == "false" || hv == "FALSE" || hv == "off" || hv == "OFF") a = 0.0f;
            else a = std::strtof(hv.c_str(), nullptr);
        }
        return std::clamp(a, 0.0f, 2.0f);
    };

    svr_->Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        const auto ts = now_epoch_s();
        const int ml = engine_.options().max_seq_len;
        json data = json::array();
        for (const std::string& suf : std::vector<std::string>{"", "-fast", "-instant", "-deep", "-unbound"}) {
            data.push_back({
                {"id", cfg_.model_id + suf},
                {"object", "model"},
                {"created", ts},
                {"owned_by", "nefon"},
                {"max_model_len", ml}
            });
        }
        res.set_content(safe_dump({{"object", "list"}, {"data", std::move(data)}}), "application/json");
    });

    svr_->Get(R"(/v1/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string req_id = req.matches[1];
        bool ok = false;
        for (const std::string& suf : std::vector<std::string>{"", "-fast", "-instant", "-deep", "-unbound"}) {
            if (req_id == cfg_.model_id + suf) { ok = true; break; }
        }
        if (!ok) {
            res.status = 404;
            res.set_content(safe_dump({{"error", {{"message", "Model not found: " + req_id}, {"type", "invalid_request_error"}}}}), "application/json");
            return;
        }
        res.set_content(safe_dump({
            {"id", req_id},
            {"object", "model"},
            {"created", now_epoch_s()},
            {"owned_by", "nefon"},
            {"max_model_len", engine_.options().max_seq_len}
        }), "application/json");
    });

    svr_->Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        ojson body;
        try {
            body = ojson::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON body\"}}", "application/json");
            return;
        }

        bool in_thinking = true;
        int effort = 75;
        Dsv41EncodedPrompt ep;
        try {
            ep = encode_openai_request(tok_, body, in_thinking, effort);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_dump({{"error", {{"message", e.what()}}}}), "application/json");
            return;
        }
        PreparedVisuals pv;
        try {
            if (!ep.image_sources.empty()) {
                pv = prepare_visuals(ep);
            } else {
                pv.expanded_ids = std::move(ep.token_ids);
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_dump({{"error", {{"message", e.what()}}}}), "application/json");
            return;
        }

        Dsv41GenParams params;
        const int req_max = (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer())
            ? body["max_completion_tokens"].get<int>()
            : ((body.contains("max_tokens") && body["max_tokens"].is_number_integer())
                ? body["max_tokens"].get<int>() : cfg_.default_max_tokens);
        params.max_tokens = std::clamp(req_max, 1, cfg_.cap_max_tokens);
        static const bool adaptive_default = []() {
            const char* e = std::getenv("NEFON_DSV41_ADAPTIVE_SAMPLER");
            return (e && std::strcmp(e, "1") == 0);
        }();
        const bool has_explicit_temp = (body.contains("temperature") && body["temperature"].is_number());
        params.temperature = has_explicit_temp ? body["temperature"].get<float>() : 0.0f;
        params.adaptive_sampling = body.contains("adaptive_sampling") && body["adaptive_sampling"].is_boolean()
            ? body["adaptive_sampling"].get<bool>() : (!has_explicit_temp && adaptive_default);
        params.top_p = (body.contains("top_p") && body["top_p"].is_number())
            ? body["top_p"].get<float>() : 0.95f;
        params.top_k = (body.contains("top_k") && body["top_k"].is_number_integer())
            ? body["top_k"].get<int>() : 40;
        params.min_p = (body.contains("min_p") && body["min_p"].is_number())
            ? std::clamp(body["min_p"].get<float>(), 0.0f, 1.0f) : 0.0f;
        params.unbound_alpha = parse_unbound_alpha(req, body, body.value("model", cfg_.model_id));
        params.use_dspark = engine_.options().enable_dspark;
        params.harness_prefix_tokens = ep.system_prefix_tokens;
        params.started_in_thinking = in_thinking;
        populate_dsh_headers(req, params);
        if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
            params.dsml_drafter = get_or_compile_dsml_trie(safe_dump_ojson(body["tools"]));
        }
        if (body.contains("response_format") && !body["response_format"].is_null()) {
            try {
                const json rf_holder = {{"response_format", json::parse(safe_dump_ojson(body["response_format"]))}};
                const auto rf_spec = ResponseFormatSpec::parse(rf_holder);
                if (rf_spec.active() && constrained_grammar_enabled()) {
                    params.response_format_json = safe_dump_ojson(body["response_format"]);
                }
            } catch (const std::exception& e) {
                total_errors_.fetch_add(1, std::memory_order_relaxed);
                res.status = 400;
                res.set_content(safe_dump({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}), "application/json");
                return;
            }
        }
        {
            int tb = 0;
            if (body.contains("think_budget_tokens") && body["think_budget_tokens"].is_number_integer()) tb = body["think_budget_tokens"].get<int>();
            else if (body.contains("thinking") && body["thinking"].is_object() && body["thinking"].contains("budget_tokens") && body["thinking"]["budget_tokens"].is_number_integer()) tb = body["thinking"]["budget_tokens"].get<int>();
            if (req.has_header("x-deepseek-harness-think-budget")) {
                const int hb = std::atoi(req.get_header_value("x-deepseek-harness-think-budget").c_str());
                if (hb > 0) tb = hb;
            }
            const std::string rm = body.value("model", cfg_.model_id);
            if (tb <= 0 && rm.size() >= 5 && rm.compare(rm.size() - 5, 5, "-fast") == 0) tb = 1536;
            params.think_budget_tokens = std::max(0, tb);
            if (body.contains("loop_guard") && body["loop_guard"].is_boolean()) {
                params.enable_loop_guard = body["loop_guard"].get<bool>();
            }
            const bool has_tools_o = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
            apply_v4_effort_and_creative_policy(body, has_tools_o, !ep.image_sources.empty(), has_explicit_temp, params);
        }
        const Dsv41ToolLoopState tool_loop_state =
            (params.enable_loop_guard && Dsv41LoopGuard::default_enabled() && body.contains("messages"))
            ? Dsv41ToolLoopState::analyze_openai_messages(body["messages"])
            : Dsv41ToolLoopState{};

        std::vector<std::string> stops;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto& s : body["stop"]) if (s.is_string()) stops.push_back(s.get<std::string>());
            }
        }

        const bool stream = http_common::json_bool_or(body, "stream", false);
        const bool include_usage = body.contains("stream_options") &&
                                   http_common::json_bool_or(body["stream_options"], "include_usage", false);
        const std::string model_name = http_common::json_string_or(body, "model", cfg_.model_id);
        const uint64_t rseq = total_requests_.fetch_add(1) + 1;
        const std::string req_id = "chatcmpl-" + std::to_string(rseq);
        const std::string call_prefix = "call_" + std::to_string(rseq) + "_";
        const std::vector<int32_t> prompt_ids = std::move(pv.expanded_ids);
        auto sp_ov_pos = std::make_shared<std::vector<int>>(std::move(pv.override_pos));
        auto sp_ov_rows = std::make_shared<std::vector<__nv_bfloat16>>(std::move(pv.override_rows));

        if (!stream) {
            Dsv41GenResult r;
            std::string raw_out;
            std::atomic<bool> dsml_clean_stop{false};
            params.clean_stop = &dsml_clean_stop;
            const bool fast_stop_dsml = !(std::getenv("NEFON_DSV41_FAST_STOP_DSML") && std::getenv("NEFON_DSV41_FAST_STOP_DSML")[0] == '0');
            bool tel_first_tok = true;
            telemetry_.begin_prefill(rseq, false, prompt_ids.size());
            LiveTelemetry::ActiveGuard tel_guard(telemetry_);
            params.on_token = [&](int32_t tid) -> bool {
                if (stop_requested_.load(std::memory_order_acquire)) return false;
                if (tel_first_tok) { tel_first_tok = false; telemetry_.mark_prefill_done(0, 1); }
                else { telemetry_.add_output_tokens(1); }
                if (tid == tok_.eos_token_id()) return true;
                raw_out += tok_.decode_token(tid);
                size_t cut = std::string::npos;
                if (!stops.empty() && match_stop_sequence(raw_out, stops, cut)) {
                    raw_out.resize(cut);
                    dsml_clean_stop.store(true, std::memory_order_release);
                    return false;
                }
                if (fast_stop_dsml && raw_out.find(detail::kDsmlCallsClose) != std::string::npos) {
                    dsml_clean_stop.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };
            r = execute_generation(prompt_ids, params, std::move(*sp_ov_pos), std::move(*sp_ov_rows));

            auto parsed = parse_dsv41_completion(raw_out, in_thinking, call_prefix);
            if (params.enable_loop_guard && Dsv41LoopGuard::default_enabled() &&
                tool_loop_state.all_calls_blocked(parsed.tool_calls)) {
                std::fprintf(stderr, "[nefon-serve] Dsv41LoopGuard blocked repeated read-only tool call (%s); pivoting once\n",
                             parsed.tool_calls[0].name.c_str());
                ojson retry_body = body;
                if (retry_body.contains("messages") && retry_body["messages"].is_array()) {
                    retry_body["messages"].push_back({
                        {"role", "user"},
                        {"content", "[System note] You already ran `" + parsed.tool_calls[0].name +
                                    "` with identical arguments multiple times with no intervening edits. "
                                    "Do NOT call it again; either take a different action or answer directly."}
                    });
                    bool r_in_think = in_thinking; int r_eff = effort;
                    auto ep_retry = encode_openai_request(tok_, retry_body, r_in_think, r_eff);
                    auto pv_retry = prepare_visuals(ep_retry);
                    raw_out.clear();
                    dsml_clean_stop.store(false, std::memory_order_release);
                    Dsv41GenParams rp = params;
                    rp.harness_prefix_tokens = ep_retry.system_prefix_tokens;
                    r = execute_generation(pv_retry.expanded_ids, rp, std::move(pv_retry.override_pos), std::move(pv_retry.override_rows));
                    r.loop_guard_triggered = true;
                    parsed = parse_dsv41_completion(raw_out, in_thinking, call_prefix);
                }
            }
            json msg_obj = {{"role", "assistant"}};
            if (!parsed.tool_calls.empty()) {
                msg_obj["content"] = parsed.content.empty() ? json(nullptr) : json(parsed.content);
                json tcs = json::array();
                for (const auto& c : parsed.tool_calls) {
                    tcs.push_back({
                        {"id", c.id},
                        {"type", "function"},
                        {"function", {{"name", c.name}, {"arguments", c.arguments_json}}}
                    });
                }
                msg_obj["tool_calls"] = std::move(tcs);
            } else {
                msg_obj["content"] = parsed.content;
            }
            if (!parsed.reasoning.empty()) msg_obj["reasoning_content"] = parsed.reasoning;

            const std::string fin = !parsed.tool_calls.empty() ? "tool_calls" : (r.finish_reason == "abort" ? "stop" : r.finish_reason);
            record_completed_request(rseq, "openai", prompt_ids.size(), r, fin, false);
            json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", now_epoch_s()},
                {"model", model_name},
                {"choices", json::array({{
                    {"index", 0},
                    {"message", std::move(msg_obj)},
                    {"finish_reason", fin}
                }})},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", r.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + r.gen_ids.size()},
                    {"prompt_tokens_details", {{"cached_tokens", r.cached_prompt_tokens}}}
                }},
                {"timings", make_timings(r)}
            };
            set_nefon_resp_headers(res, r, engine_.paged_kv_enabled(), req_id);
            res.set_content(safe_dump(resp), "application/json");
            return;
        }

        // Streaming SSE (OpenAI)
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_header("x-nefon-paged-kv", engine_.paged_kv_enabled() ? "1" : "0");
        res.set_header("X-Nefon-Request-Id", req_id);
        res.set_chunked_content_provider("text/event-stream",
            [this, prompt_ids, params, stops, model_name, req_id, rseq, call_prefix, in_thinking, include_usage, sp_ov_pos, sp_ov_rows](size_t, httplib::DataSink& sink) mutable {
                struct StreamState {
                    std::mutex mtx;
                    std::condition_variable cv;
                    std::deque<std::string> chunks;
                    bool done = false;
                    std::atomic<bool> aborted{false};
                };
                auto st = std::make_shared<StreamState>();
                std::thread worker([this, st, &sink, prompt_ids, params, stops, model_name, req_id, rseq, call_prefix, in_thinking, include_usage, sp_ov_pos, sp_ov_rows]() mutable {
                    telemetry_.begin_prefill(rseq, false, prompt_ids.size());
                    LiveTelemetry::ActiveGuard tel_guard(telemetry_);
                    bool tel_first_tok = true;
                    DsmlStreamParser parser(in_thinking, call_prefix);
                    std::string raw_acc;
                    int next_tc_idx = 0;
                    auto push_delta = [&](const json& delta, const json& finish_reason, const json* usage = nullptr, const json* timings = nullptr) {
                        json ev = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", now_epoch_s()},
                            {"model", model_name},
                            {"choices", delta.is_null() ? json::array() : json::array({{
                                {"index", 0},
                                {"delta", delta},
                                {"finish_reason", finish_reason}
                            }})}
                        };
                        if (usage) ev["usage"] = *usage;
                        if (timings) ev["timings"] = *timings;
                        std::lock_guard<std::mutex> qlk(st->mtx);
                        st->chunks.push_back("data: " + safe_dump(ev) + "\n\n");
                        st->cv.notify_one();
                    };
                    auto dsml_clean_stop = std::make_shared<std::atomic<bool>>(false);
                    params.clean_stop = dsml_clean_stop.get();
                    const bool fast_stop_dsml = !(std::getenv("NEFON_DSV41_FAST_STOP_DSML") && std::getenv("NEFON_DSV41_FAST_STOP_DSML")[0] == '0');
                    auto emit_events = [&](const DsmlStreamEvents& ev) {
                        if (!ev.reasoning_delta.empty()) push_delta({{"reasoning_content", ev.reasoning_delta}}, nullptr);
                        if (!ev.content_delta.empty()) push_delta({{"content", ev.content_delta}}, nullptr);
                        for (const auto& d : ev.tool_deltas) {
                            if (d.is_start) {
                                next_tc_idx = std::max(next_tc_idx, d.index + 1);
                                json tc = {{
                                    {"index", d.index},
                                    {"id", d.id},
                                    {"type", "function"},
                                    {"function", {{"name", d.name}, {"arguments", d.arguments_delta}}}
                                }};
                                push_delta({{"tool_calls", std::move(tc)}}, nullptr);
                            } else if (!d.arguments_delta.empty()) {
                                json tc = {{
                                    {"index", d.index},
                                    {"function", {{"arguments", d.arguments_delta}}}
                                }};
                                push_delta({{"tool_calls", std::move(tc)}}, nullptr);
                            }
                        }
                    };
                    push_delta({{"role", "assistant"}}, nullptr);
                    params.on_token = [&](int32_t tid) -> bool {
                        if (stop_requested_.load(std::memory_order_acquire) || st->aborted.load(std::memory_order_acquire) || !sink.is_writable()) {
                            st->aborted.store(true, std::memory_order_release);
                            return false;
                        }
                        if (tel_first_tok) { tel_first_tok = false; telemetry_.mark_prefill_done(0, 1); }
                        else { telemetry_.add_output_tokens(1); }
                        if (tid == tok_.eos_token_id()) return true;
                        const std::string piece = tok_.decode_token(tid);
                        raw_acc += piece;
                        size_t cut = std::string::npos;
                        if (!stops.empty() && match_stop_sequence(raw_acc, stops, cut)) {
                            const size_t prev_len = raw_acc.size() - piece.size();
                            if (cut > prev_len) emit_events(parser.feed(piece.substr(0, cut - prev_len)));
                            dsml_clean_stop->store(true, std::memory_order_release);
                            return false;
                        }
                        if (!piece.empty()) {
                            auto ev = parser.feed(piece);
                            const bool closed = ev.calls_closed;
                            emit_events(ev);
                            if (closed && fast_stop_dsml) {
                                dsml_clean_stop->store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        return true;
                    };
                    Dsv41GenResult r;
                    try {
                        r = execute_generation(prompt_ids, params, std::move(*sp_ov_pos), std::move(*sp_ov_rows));
                    } catch (...) {
                        total_errors_.fetch_add(1, std::memory_order_relaxed);
                    }
                    emit_events(parser.finish());
                    const std::string fin = (next_tc_idx > 0) ? "tool_calls" : (r.finish_reason == "abort" ? "stop" : r.finish_reason);
                    record_completed_request(rseq, "openai", prompt_ids.size(), r, fin, true);
                    push_delta(json::object(), fin);
                    if (include_usage) {
                        json usage = {
                            {"prompt_tokens", prompt_ids.size()},
                            {"completion_tokens", r.gen_ids.size()},
                            {"total_tokens", prompt_ids.size() + r.gen_ids.size()},
                            {"prompt_tokens_details", {{"cached_tokens", r.cached_prompt_tokens}}}
                        };
                        json tim = make_timings(r);
                        push_delta(nullptr, nullptr, &usage, &tim);
                    }
                    {
                        std::lock_guard<std::mutex> qlk(st->mtx);
                        st->chunks.push_back("data: [DONE]\n\n");
                        st->done = true;
                        st->cv.notify_all();
                    }
                });

                auto last_write = std::chrono::steady_clock::now();
                constexpr auto kKeepalive = std::chrono::seconds(15);
                if (!sink.write(": ok\n\n", 6)) {
                    st->aborted.store(true, std::memory_order_release);
                }
                while (!st->aborted.load(std::memory_order_acquire)) {
                    std::string out;
                    {
                        std::unique_lock<std::mutex> qlk(st->mtx);
                        st->cv.wait_for(qlk, std::chrono::milliseconds(50), [&] { return !st->chunks.empty() || st->done; });
                        if (!st->chunks.empty()) {
                            out = std::move(st->chunks.front());
                            st->chunks.pop_front();
                        } else if (st->done) {
                            break;
                        } else if (!sink.is_writable()) {
                            st->aborted.store(true, std::memory_order_release);
                            break;
                        } else if (std::chrono::steady_clock::now() - last_write >= kKeepalive) {
                            out = ": keepalive\n\n";
                        } else {
                            continue;
                        }
                    }
                    if (!out.empty()) {
                        if (!sink.write(out.data(), out.size())) {
                            st->aborted.store(true, std::memory_order_release);
                            break;
                        }
                        last_write = std::chrono::steady_clock::now();
                    }
                }
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    // Anthropic-compatible POST /v1/messages/count_tokens
    svr_->Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            ojson ab = ojson::parse(req.body);
            ojson ob = anthropic_to_openai_body(ab);
            bool in_th = false; int eff = 75;
            auto ep = encode_openai_request(tok_, ob, in_th, eff);
            res.set_content(safe_dump({{"input_tokens", ep.token_ids.size()}}), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_dump({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
        }
    });

    // Anthropic-compatible POST /v1/messages
    svr_->Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        ojson ab, ob;
        bool in_thinking = false; int effort = 75;
        Dsv41EncodedPrompt ep;
        try {
            ab = ojson::parse(req.body);
            ob = anthropic_to_openai_body(ab);
            ep = encode_openai_request(tok_, ob, in_thinking, effort);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_dump({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
            return;
        }
        PreparedVisuals pv;
        try {
            if (!ep.image_sources.empty()) {
                pv = prepare_visuals(ep);
            } else {
                pv.expanded_ids = std::move(ep.token_ids);
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(safe_dump({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}), "application/json");
            return;
        }

        Dsv41GenParams params;
        params.max_tokens = std::clamp(
            (ab.contains("max_tokens") && ab["max_tokens"].is_number_integer()) ? ab["max_tokens"].get<int>() : cfg_.default_max_tokens,
            1, cfg_.cap_max_tokens);
        static const bool adaptive_default_m = []() {
            const char* e = std::getenv("NEFON_DSV41_ADAPTIVE_SAMPLER");
            return (e && std::strcmp(e, "1") == 0);
        }();
        const bool has_explicit_temp_m = (ab.contains("temperature") && ab["temperature"].is_number());
        params.temperature = has_explicit_temp_m ? ab["temperature"].get<float>() : 0.0f;
        params.adaptive_sampling = ab.contains("adaptive_sampling") && ab["adaptive_sampling"].is_boolean()
            ? ab["adaptive_sampling"].get<bool>() : (!has_explicit_temp_m && adaptive_default_m);
        params.top_p = (ab.contains("top_p") && ab["top_p"].is_number())
            ? ab["top_p"].get<float>() : 0.95f;
        params.top_k = (ab.contains("top_k") && ab["top_k"].is_number_integer())
            ? ab["top_k"].get<int>() : 40;
        params.min_p = (ab.contains("min_p") && ab["min_p"].is_number())
            ? std::clamp(ab["min_p"].get<float>(), 0.0f, 1.0f) : 0.0f;
        params.unbound_alpha = parse_unbound_alpha(req, ab, ab.value("model", cfg_.model_id));
        params.use_dspark = engine_.options().enable_dspark;
        params.harness_prefix_tokens = ep.system_prefix_tokens;
        params.started_in_thinking = in_thinking;
        populate_dsh_headers(req, params);
        if (ob.contains("tools") && ob["tools"].is_array() && !ob["tools"].empty()) {
            params.dsml_drafter = get_or_compile_dsml_trie(safe_dump_ojson(ob["tools"]));
        }
        {
            int tb = 0;
            if (ab.contains("thinking") && ab["thinking"].is_object() &&
                ab["thinking"].contains("budget_tokens") && ab["thinking"]["budget_tokens"].is_number_integer()) {
                tb = ab["thinking"]["budget_tokens"].get<int>();
            }
            if (req.has_header("x-deepseek-harness-think-budget")) {
                const int hb = std::atoi(req.get_header_value("x-deepseek-harness-think-budget").c_str());
                if (hb > 0) tb = hb;
            }
            const std::string rm = ab.value("model", cfg_.model_id);
            if (tb <= 0 && rm.size() >= 5 && rm.compare(rm.size() - 5, 5, "-fast") == 0) tb = 1536;
            params.think_budget_tokens = std::max(0, tb);
            if (ab.contains("loop_guard") && ab["loop_guard"].is_boolean()) {
                params.enable_loop_guard = ab["loop_guard"].get<bool>();
            }
            const bool has_tools_m = ob.contains("tools") && ob["tools"].is_array() && !ob["tools"].empty();
            apply_v4_effort_and_creative_policy(ob, has_tools_m, !ep.image_sources.empty(), has_explicit_temp_m, params);
        }
        const Dsv41ToolLoopState tool_loop_state =
            (params.enable_loop_guard && Dsv41LoopGuard::default_enabled() && ob.contains("messages"))
            ? Dsv41ToolLoopState::analyze_openai_messages(ob["messages"])
            : Dsv41ToolLoopState{};
        std::vector<std::string> stops;
        if (ab.contains("stop_sequences") && ab["stop_sequences"].is_array()) {
            for (const auto& s : ab["stop_sequences"]) if (s.is_string()) stops.push_back(s.get<std::string>());
        }
        const bool stream = ab.value("stream", false);
        const std::string model_name = ab.value("model", cfg_.model_id);
        const uint64_t rseq = total_requests_.fetch_add(1) + 1;
        const std::string msg_id = "msg_" + std::to_string(rseq);
        const std::string call_prefix = "toolu_" + std::to_string(rseq) + "_";
        const std::vector<int32_t> prompt_ids = std::move(pv.expanded_ids);
        auto sp_ov_pos = std::make_shared<std::vector<int>>(std::move(pv.override_pos));
        auto sp_ov_rows = std::make_shared<std::vector<__nv_bfloat16>>(std::move(pv.override_rows));

        if (!stream) {
            Dsv41GenResult r;
            std::string raw_out;
            bool hit_stop_seq = false;
            std::atomic<bool> dsml_clean_stop{false};
            params.clean_stop = &dsml_clean_stop;
            const bool fast_stop_dsml = !(std::getenv("NEFON_DSV41_FAST_STOP_DSML") && std::getenv("NEFON_DSV41_FAST_STOP_DSML")[0] == '0');
            bool tel_first_tok = true;
            telemetry_.begin_prefill(rseq, true, prompt_ids.size());
            LiveTelemetry::ActiveGuard tel_guard(telemetry_);
            params.on_token = [&](int32_t tid) -> bool {
                if (stop_requested_.load(std::memory_order_acquire)) return false;
                if (tel_first_tok) { tel_first_tok = false; telemetry_.mark_prefill_done(0, 1); }
                else { telemetry_.add_output_tokens(1); }
                if (tid == tok_.eos_token_id()) return true;
                raw_out += tok_.decode_token(tid);
                size_t cut = std::string::npos;
                if (!stops.empty() && match_stop_sequence(raw_out, stops, cut)) {
                    raw_out.resize(cut);
                    hit_stop_seq = true;
                    dsml_clean_stop.store(true, std::memory_order_release);
                    return false;
                }
                if (fast_stop_dsml && raw_out.find(detail::kDsmlCallsClose) != std::string::npos) {
                    dsml_clean_stop.store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };
            r = execute_generation(prompt_ids, params, std::move(*sp_ov_pos), std::move(*sp_ov_rows));

            auto parsed = parse_dsv41_completion(raw_out, in_thinking, call_prefix);
            if (params.enable_loop_guard && Dsv41LoopGuard::default_enabled() &&
                tool_loop_state.all_calls_blocked(parsed.tool_calls)) {
                std::fprintf(stderr, "[nefon-serve] Dsv41LoopGuard (/v1/messages) blocked repeated read-only tool call (%s); pivoting once\n",
                             parsed.tool_calls[0].name.c_str());
                ojson retry_ob = ob;
                if (retry_ob.contains("messages") && retry_ob["messages"].is_array()) {
                    retry_ob["messages"].push_back({
                        {"role", "user"},
                        {"content", "[System note] You already ran `" + parsed.tool_calls[0].name +
                                    "` with identical arguments multiple times with no intervening edits. "
                                    "Do NOT call it again; either take a different action or answer directly."}
                    });
                    bool r_in_think = in_thinking; int r_eff = effort;
                    auto ep_retry = encode_openai_request(tok_, retry_ob, r_in_think, r_eff);
                    auto pv_retry = prepare_visuals(ep_retry);
                    raw_out.clear();
                    dsml_clean_stop.store(false, std::memory_order_release);
                    Dsv41GenParams rp = params;
                    rp.harness_prefix_tokens = ep_retry.system_prefix_tokens;
                    r = execute_generation(pv_retry.expanded_ids, rp, std::move(pv_retry.override_pos), std::move(pv_retry.override_rows));
                    r.loop_guard_triggered = true;
                    parsed = parse_dsv41_completion(raw_out, in_thinking, call_prefix);
                }
            }
            json content = json::array();
            if (!parsed.reasoning.empty()) content.push_back({{"type", "thinking"}, {"thinking", parsed.reasoning}});
            if (!parsed.content.empty()) content.push_back({{"type", "text"}, {"text", parsed.content}});
            for (const auto& c : parsed.tool_calls) {
                json inp = json::object();
                try { inp = json::parse(c.arguments_json); } catch (...) {}
                content.push_back({{"type", "tool_use"}, {"id", c.id}, {"name", c.name}, {"input", std::move(inp)}});
            }
            const std::string stop_reason = !parsed.tool_calls.empty() ? "tool_use"
                : (hit_stop_seq ? "stop_sequence" : (r.finish_reason == "length" ? "max_tokens" : "end_turn"));
            record_completed_request(rseq, "anthropic", prompt_ids.size(), r, stop_reason, false);
            const size_t uncached = (prompt_ids.size() > static_cast<size_t>(r.cached_prompt_tokens))
                ? (prompt_ids.size() - static_cast<size_t>(r.cached_prompt_tokens)) : 0;
            json resp = {
                {"id", msg_id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model_name},
                {"content", std::move(content)},
                {"stop_reason", stop_reason},
                {"stop_sequence", nullptr},
                {"usage", {
                    {"input_tokens", uncached},
                    {"cache_creation_input_tokens", (prompt_ids.size() >= 64 && uncached > 0) ? uncached : 0},
                    {"cache_read_input_tokens", r.cached_prompt_tokens},
                    {"output_tokens", r.gen_ids.size()}
                }}
            };
            set_nefon_resp_headers(res, r, engine_.paged_kv_enabled(), msg_id);
            res.set_content(safe_dump(resp), "application/json");
            return;
        }

        // Streaming SSE (Anthropic)
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_header("x-nefon-paged-kv", engine_.paged_kv_enabled() ? "1" : "0");
        res.set_header("X-Nefon-Request-Id", msg_id);
        res.set_chunked_content_provider("text/event-stream",
            [this, prompt_ids, params, stops, model_name, msg_id, rseq, call_prefix, in_thinking, sp_ov_pos, sp_ov_rows](size_t, httplib::DataSink& sink) mutable {
                struct StreamState {
                    std::mutex mtx;
                    std::condition_variable cv;
                    std::deque<std::string> chunks;
                    bool done = false;
                    std::atomic<bool> aborted{false};
                };
                auto st = std::make_shared<StreamState>();
                std::thread worker([this, st, &sink, prompt_ids, params, stops, model_name, msg_id, rseq, call_prefix, in_thinking, sp_ov_pos, sp_ov_rows]() mutable {
                    telemetry_.begin_prefill(rseq, true, prompt_ids.size());
                    LiveTelemetry::ActiveGuard tel_guard(telemetry_);
                    bool tel_first_tok = true;
                    auto qev = [&](const std::string& ev_name, const json& data) {
                        std::lock_guard<std::mutex> qlk(st->mtx);
                        st->chunks.push_back("event: " + ev_name + "\ndata: " + safe_dump(data) + "\n\n");
                        st->cv.notify_one();
                    };
                    qev("message_start", {
                        {"type", "message_start"},
                        {"message", {
                            {"id", msg_id}, {"type", "message"}, {"role", "assistant"}, {"model", model_name},
                            {"content", json::array()}, {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                            {"usage", {{"input_tokens", prompt_ids.size()}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", 0}, {"output_tokens", 0}}}
                        }}
                    });
                    int cur_kind = 0; // 0=none, 1=thinking, 2=text
                    int cur_idx = -1, next_idx = 0, tc_cnt = 0;
                    auto close_blk = [&]() {
                        if (cur_kind != 0) {
                            qev("content_block_stop", {{"type", "content_block_stop"}, {"index", cur_idx}});
                            cur_kind = 0;
                        }
                    };
                    auto emit_ev = [&](const DsmlStreamEvents& ev) {
                        if (!ev.reasoning_delta.empty()) {
                            if (cur_kind != 1) { close_blk(); cur_idx = next_idx++; cur_kind = 1; qev("content_block_start", {{"type", "content_block_start"}, {"index", cur_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}}); }
                            qev("content_block_delta", {{"type", "content_block_delta"}, {"index", cur_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", ev.reasoning_delta}}}});
                        }
                        if (!ev.content_delta.empty()) {
                            if (cur_kind != 2) { close_blk(); cur_idx = next_idx++; cur_kind = 2; qev("content_block_start", {{"type", "content_block_start"}, {"index", cur_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}}); }
                            qev("content_block_delta", {{"type", "content_block_delta"}, {"index", cur_idx}, {"delta", {{"type", "text_delta"}, {"text", ev.content_delta}}}});
                        }
                        for (const auto& d : ev.tool_deltas) {
                            if (d.is_start) {
                                close_blk();
                                cur_idx = next_idx++;
                                cur_kind = 3;
                                ++tc_cnt;
                                qev("content_block_start", {{"type", "content_block_start"}, {"index", cur_idx}, {"content_block", {{"type", "tool_use"}, {"id", d.id}, {"name", d.name}, {"input", json::object()}}}});
                                if (!d.arguments_delta.empty()) {
                                    qev("content_block_delta", {{"type", "content_block_delta"}, {"index", cur_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", d.arguments_delta}}}});
                                }
                            } else {
                                if (!d.arguments_delta.empty() && cur_kind == 3) {
                                    qev("content_block_delta", {{"type", "content_block_delta"}, {"index", cur_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", d.arguments_delta}}}});
                                }
                            }
                            if (d.is_end && cur_kind == 3) {
                                close_blk();
                            }
                        }
                    };
                    auto dsml_clean_stop = std::make_shared<std::atomic<bool>>(false);
                    params.clean_stop = dsml_clean_stop.get();
                    const bool fast_stop_dsml = !(std::getenv("NEFON_DSV41_FAST_STOP_DSML") && std::getenv("NEFON_DSV41_FAST_STOP_DSML")[0] == '0');
                    DsmlStreamParser parser(in_thinking, call_prefix);
                    std::string raw_acc;
                    bool hit_stop_seq = false;
                    params.on_token = [&](int32_t tid) -> bool {
                        if (stop_requested_.load(std::memory_order_acquire) || st->aborted.load(std::memory_order_acquire) || !sink.is_writable()) {
                            st->aborted.store(true, std::memory_order_release);
                            return false;
                        }
                        if (tel_first_tok) { tel_first_tok = false; telemetry_.mark_prefill_done(0, 1); }
                        else { telemetry_.add_output_tokens(1); }
                        if (tid == tok_.eos_token_id()) return true;
                        const std::string piece = tok_.decode_token(tid);
                        raw_acc += piece;
                        size_t cut = std::string::npos;
                        if (!stops.empty() && match_stop_sequence(raw_acc, stops, cut)) {
                            const size_t prev_len = raw_acc.size() - piece.size();
                            if (cut > prev_len) emit_ev(parser.feed(piece.substr(0, cut - prev_len)));
                            hit_stop_seq = true;
                            dsml_clean_stop->store(true, std::memory_order_release);
                            return false;
                        }
                        if (!piece.empty()) {
                            auto ev = parser.feed(piece);
                            const bool closed = ev.calls_closed;
                            emit_ev(ev);
                            if (closed && fast_stop_dsml) {
                                dsml_clean_stop->store(true, std::memory_order_release);
                                return false;
                            }
                        }
                        return true;
                    };
                    Dsv41GenResult r;
                    try {
                        r = execute_generation(prompt_ids, params, std::move(*sp_ov_pos), std::move(*sp_ov_rows));
                    } catch (...) {
                        total_errors_.fetch_add(1, std::memory_order_relaxed);
                    }
                    emit_ev(parser.finish());
                    close_blk();

                    const std::string sr = (tc_cnt > 0) ? "tool_use" : (hit_stop_seq ? "stop_sequence" : (r.finish_reason == "length" ? "max_tokens" : "end_turn"));
                    record_completed_request(rseq, "anthropic", prompt_ids.size(), r, sr, true);
                    const size_t uncached_s = (prompt_ids.size() > static_cast<size_t>(r.cached_prompt_tokens))
                        ? (prompt_ids.size() - static_cast<size_t>(r.cached_prompt_tokens)) : 0;
                    qev("message_delta", {
                        {"type", "message_delta"},
                        {"delta", {{"stop_reason", sr}, {"stop_sequence", nullptr}}},
                        {"usage", {
                            {"input_tokens", uncached_s},
                            {"cache_creation_input_tokens", (prompt_ids.size() >= 64 && uncached_s > 0) ? uncached_s : 0},
                            {"cache_read_input_tokens", r.cached_prompt_tokens},
                            {"output_tokens", r.gen_ids.size()}
                        }}
                    });
                    qev("message_stop", {{"type", "message_stop"}});
                    {
                        std::lock_guard<std::mutex> qlk(st->mtx);
                        st->done = true;
                        st->cv.notify_all();
                    }
                });

                auto last_write = std::chrono::steady_clock::now();
                constexpr auto kKeepalive = std::chrono::seconds(15);
                if (!sink.write(": ok\n\n", 6)) {
                    st->aborted.store(true, std::memory_order_release);
                }
                while (!st->aborted.load(std::memory_order_acquire)) {
                    std::string out;
                    {
                        std::unique_lock<std::mutex> qlk(st->mtx);
                        st->cv.wait_for(qlk, std::chrono::milliseconds(50), [&] { return !st->chunks.empty() || st->done; });
                        if (!st->chunks.empty()) {
                            out = std::move(st->chunks.front());
                            st->chunks.pop_front();
                        } else if (st->done) {
                            break;
                        } else if (!sink.is_writable()) {
                            st->aborted.store(true, std::memory_order_release);
                            break;
                        } else if (std::chrono::steady_clock::now() - last_write >= kKeepalive) {
                            out = ": keepalive\n\n";
                        } else {
                            continue;
                        }
                    }
                    if (!out.empty()) {
                        if (!sink.write(out.data(), out.size())) {
                            st->aborted.store(true, std::memory_order_release);
                            break;
                        }
                        last_write = std::chrono::steady_clock::now();
                    }
                }
                if (worker.joinable()) worker.join();
                sink.done();
                return true;
            });
    });

    const std::string sf = engine_.options().session_file;
    if (!sf.empty()) {
        std::lock_guard<std::mutex> lk(gen_mtx_);
        (void)engine_.load_prefix_ring_disk(sf);
        (void)engine_.load_prefix_ring_disk(sf + ".harness");
    }

    start_batch_loop();
    std::printf("[nefon-serve] DeepSeek-V4.1 HTTP server listening on http://%s:%d (auth=%s, sse_keepalive=15s, max_batch=%d, prefill_chunk=%d, vision_max=%d, prefix_cache=%.1f GiB, session_resume=%s)\n",
                cfg_.host.c_str(), cfg_.port, required_api_key.empty() ? "disabled" : "NEFON_API_KEY",
                engine_.max_batch_slots(), engine_.options().prefill_chunk, cfg_.vision_max_attachments,
                engine_.prefix_cache_limit_bytes() / (1024.0 * 1024.0 * 1024.0),
                sf.empty() ? "off" : sf.c_str());
    std::fflush(stdout);
    svr_->listen(cfg_.host, cfg_.port);
    stop_batch_loop();

    if (!sf.empty()) {
        std::lock_guard<std::mutex> lk(gen_mtx_);
        (void)engine_.save_prefix_ring_disk(sf);
        if (engine_.prefix_cache_pinned() > 0) {
            (void)engine_.save_prefix_ring_disk(sf + ".harness", /*pinned_only=*/true, /*max_bytes=*/1024ULL << 20);
        }
        const char* hp_env = std::getenv("NEFON_DSV41_SAVE_HOT_PATH");
        if ((hp_env && hp_env[0] != '\0') || total_output_tokens_.load() >= 10000) {
            engine_.save_hot_profile((hp_env && hp_env[0] != '\0') ? std::string(hp_env) : (sf + ".hot_live.txt"));
        }
    }
}

} // namespace dsv41
} // namespace hf
