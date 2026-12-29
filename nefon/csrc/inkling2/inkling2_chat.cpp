#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "inkling2_chat.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace hf {
namespace inkling2 {

namespace {

std::string format_effort_block(const std::string& effort_str) {
    static const std::unordered_map<std::string, std::string> kMap = {
        {"none", "0"},
        {"minimal", "0.1"},
        {"low", "0.2"},
        {"medium", "0.7"},
        {"high", "0.9"},
        {"xhigh", "0.99"},
        {"max", "0.99"},
    };
    std::string val = "0.9";
    auto it = kMap.find(effort_str);
    if (it != kMap.end()) {
        val = it->second;
    } else if (!effort_str.empty()) {
        try {
            double num = std::stod(effort_str);
            if (num <= 0.0) val = "0";
            else if (num >= 0.99) val = "0.99";
            else {
                std::ostringstream oss;
                oss << num;
                val = oss.str();
            }
        } catch (...) {
            val = "0.9";
        }
    }
    return "<|message_system|><|content_text|>Thinking effort level: " + val + "<|end_message|>";
}

std::string role_prefix(const std::string& role) {
    if (role == "user") return "<|message_user|>";
    if (role == "assistant") return "<|message_model|>";
    if (role == "system") return "<|message_system|>";
    if (role == "tool") return "<|message_tool|>";
    return "<|message_user|>";
}

// GPT-2 ByteLevel BPE byte <-> unicode table
void build_byte_level_tables(std::string byte_to_utf8[256], std::unordered_map<std::string, uint8_t>& utf8_to_byte) {
    auto encode_utf8 = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(char(cp));
        } else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
        return s;
    };

    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? uint32_t(b) : uint32_t(256 + extra++);
        std::string u = encode_utf8(cp);
        byte_to_utf8[b] = u;
        utf8_to_byte[u] = uint8_t(b);
    }
}

std::string decode_byte_level_piece(const std::string& piece, const std::unordered_map<std::string, uint8_t>& utf8_to_byte) {
    std::string out;
    size_t i = 0;
    while (i < piece.size()) {
        unsigned char c = static_cast<unsigned char>(piece[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        if (i + len > piece.size()) len = piece.size() - i;
        std::string ch = piece.substr(i, len);
        auto it = utf8_to_byte.find(ch);
        if (it != utf8_to_byte.end()) out.push_back(char(it->second));
        else out.append(ch);
        i += len;
    }
    return out;
}

} // namespace

std::string format_inkling2_chat_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const std::string& reasoning_effort)
{
    std::string out;

    // 1. Optional tool declarations
    if (tools.is_array() && !tools.empty()) {
        nlohmann::json specs = nlohmann::json::array();
        for (const auto& tool : tools) {
            const auto& fn = tool.contains("function") ? tool["function"] : tool;
            nlohmann::json spec = nlohmann::json::object();
            spec["description"] = fn.value("description", "");
            spec["name"]        = fn.value("name", "");
            spec["parameters"]  = fn.contains("parameters") ? fn["parameters"] : nlohmann::json::object();
            spec["type"]        = tool.value("type", "function");
            specs.push_back(std::move(spec));
        }
        out += "<|message_system|>tool_declare<|content_xml|>";
        out += specs.dump();
        out += "<|end_message|>";
    }

    // 2. Messages
    bool effort_emitted = false;
    if (messages.is_array()) {
        for (size_t mi = 0; mi < messages.size(); ++mi) {
            const auto& msg = messages[mi];
            const std::string role = msg.value("role", "user");

            if (!effort_emitted && role != "system") {
                out += format_effort_block(reasoning_effort);
                effort_emitted = true;
            }

            std::string header = role_prefix(role);
            if (role == "tool") {
                if (msg.contains("name") && msg["name"].is_string() && !msg["name"].get<std::string>().empty()) {
                    header += msg["name"].get<std::string>();
                } else if (msg.contains("tool_call_id") && msg["tool_call_id"].is_string()) {
                    const std::string tcid = msg["tool_call_id"].get<std::string>();
                    bool matched = false;
                    for (size_t pi = mi; pi-- > 0 && !matched;) {
                        const auto& prev = messages[pi];
                        if (prev.value("role", "") == "assistant" && prev.contains("tool_calls") && prev["tool_calls"].is_array()) {
                            for (const auto& tc : prev["tool_calls"]) {
                                if (tc.value("id", "") == tcid && tc.contains("function") && tc["function"].contains("name")) {
                                    header += tc["function"]["name"].get<std::string>();
                                    matched = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if (role == "assistant" && msg.contains("name") && msg["name"].is_string()) {
                header += msg["name"].get<std::string>();
            }

            const bool has_tool_calls = (role == "assistant" && msg.contains("tool_calls") &&
                                         msg["tool_calls"].is_array() && !msg["tool_calls"].empty());
            const bool has_reasoning  = (role == "assistant" && msg.contains("reasoning_content") &&
                                         msg["reasoning_content"].is_string() && !msg["reasoning_content"].get<std::string>().empty());

            if (has_reasoning) {
                out += header + "<|content_thinking|>" + msg["reasoning_content"].get<std::string>() + "<|end_message|>";
            }

            if (msg.contains("content") && msg["content"].is_string()) {
                const std::string c = msg["content"].get<std::string>();
                if (!c.empty() || !(role == "assistant" && (has_tool_calls || has_reasoning))) {
                    out += header + "<|content_text|>" + c + "<|end_message|>";
                }
            } else if (msg.contains("content") && msg["content"].is_array()) {
                for (const auto& part : msg["content"]) {
                    if (part.is_string()) {
                        out += header + "<|content_text|>" + part.get<std::string>() + "<|end_message|>";
                    } else if (part.is_object()) {
                        const std::string ptype = part.value("type", "text");
                        if (ptype == "text" || ptype == "input_text") {
                            out += header + "<|content_text|>" + part.value("text", "") + "<|end_message|>";
                        } else if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
                            out += header + "<|content_image|><|unused_200054|><|end_message|>";
                        }
                    }
                }
            }

            if (has_tool_calls) {
                for (const auto& tc : msg["tool_calls"]) {
                    if (!tc.contains("function")) continue;
                    const auto& fn = tc["function"];
                    const std::string fname = fn.value("name", "");
                    nlohmann::json args = nlohmann::json::object();
                    if (fn.contains("arguments")) {
                        if (fn["arguments"].is_string()) {
                            try { args = nlohmann::json::parse(fn["arguments"].get<std::string>()); } catch (...) {}
                        } else if (fn["arguments"].is_object()) {
                            args = fn["arguments"];
                        }
                    }
                    nlohmann::json payload = {{"name", fname}, {"args", args}};
                    out += "<|message_model|>" + fname + "<|content_invoke_tool_json|>" + payload.dump() + "<|end_message|>";
                }
            }

            if (role == "assistant") {
                out += "<|content_model_end_sampling|>";
            }
        }
    }

    if (!effort_emitted) {
        out += format_effort_block(reasoning_effort);
    }

    return out;
}

ParsedInkling2Response parse_inkling2_response(std::string_view raw_text) {
    ParsedInkling2Response res;
    constexpr std::string_view kModel    = "<|message_model|>";
    constexpr std::string_view kThink    = "<|content_thinking|>";
    constexpr std::string_view kText     = "<|content_text|>";
    constexpr std::string_view kTool     = "<|content_invoke_tool_json|>";
    constexpr std::string_view kEndMsg   = "<|end_message|>";
    constexpr std::string_view kEndSamp  = "<|content_model_end_sampling|>";

    size_t pos = 0;

    // Strip trailing end_sampling marker if present
    size_t samp = raw_text.find(kEndSamp);
    if (samp != std::string_view::npos) {
        raw_text = raw_text.substr(0, samp);
    }

    // If the model emitted plain text without Inkling-2 control tags, return as content directly
    if (raw_text.find(kThink) == std::string_view::npos &&
        raw_text.find(kText) == std::string_view::npos &&
        raw_text.find(kTool) == std::string_view::npos) {
        size_t end_m = raw_text.find(kEndMsg);
        if (end_m != std::string_view::npos) raw_text = raw_text.substr(0, end_m);
        res.content = std::string(raw_text);
        return res;
    }

    while (pos < raw_text.size()) {
        size_t p_think = raw_text.find(kThink, pos);
        size_t p_text  = raw_text.find(kText, pos);
        size_t p_tool  = raw_text.find(kTool, pos);

        size_t next = std::min({p_think, p_text, p_tool});
        if (next == std::string_view::npos) break;

        int kind = (next == p_think) ? 0 : ((next == p_text) ? 1 : 2);
        size_t tag_len = (kind == 0) ? kThink.size() : ((kind == 1) ? kText.size() : kTool.size());
        size_t body_start = next + tag_len;
        size_t body_end = raw_text.find(kEndMsg, body_start);
        std::string_view body = (body_end == std::string_view::npos)
            ? raw_text.substr(body_start)
            : raw_text.substr(body_start, body_end - body_start);

        if (kind == 0) {
            if (!res.reasoning_content.empty()) res.reasoning_content += "\n";
            res.reasoning_content.append(body);
        } else if (kind == 1) {
            res.content.append(body);
        } else {
            static std::atomic<uint64_t> g_inkling2_call_seq{0};
            try {
                auto j = nlohmann::json::parse(body);
                std::string name = j.value("name", "");
                std::string args_str = "{}";
                const nlohmann::json* arg_val = nullptr;
                if (j.contains("args")) arg_val = &j["args"];
                else if (j.contains("arguments")) arg_val = &j["arguments"];
                if (arg_val) {
                    if (arg_val->is_string()) {
                        try {
                            auto parsed_args = nlohmann::json::parse(arg_val->get<std::string>());
                            args_str = parsed_args.dump();
                        } catch (...) {
                            args_str = arg_val->get<std::string>();
                        }
                    } else if (!arg_val->is_null()) {
                        args_str = arg_val->dump();
                    }
                }
                uint64_t seq = ++g_inkling2_call_seq;
                res.tool_calls.push_back({
                    {"id", "call_inkling2_" + std::to_string(seq)},
                    {"type", "function"},
                    {"function", {{"name", name}, {"arguments", args_str}}}
                });
            } catch (...) {
                // Ignore malformed tool JSON
            }
        }

        if (body_end == std::string_view::npos) break;
        pos = body_end + kEndMsg.size();
        // Skip optional <|message_model|> prefix before next block
        if (raw_text.substr(pos).starts_with(kModel)) {
            pos += kModel.size();
        }
    }
    return res;
}

Inkling2Tokenizer::~Inkling2Tokenizer() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
}

void Inkling2Tokenizer::load(const std::string& model_dir) {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
    const std::string tj_path = model_dir + "/tokenizer.json";
    std::ifstream f(tj_path);
    if (!f.is_open()) {
        throw std::runtime_error("Inkling2Tokenizer: failed to open " + tj_path);
    }
    nlohmann::json root;
    f >> root;

    // Extract PCRE2 pre-tokenizer regex from tokenizer.json (default: o200k_base pattern)
    std::string pat =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}"
        "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
        "|\\s*[\\r\\n]+"
        "|\\s+(?!\\S)"
        "|\\s+";
    if (root.contains("pre_tokenizer") && root["pre_tokenizer"].is_object()) {
        const auto& pt = root["pre_tokenizer"];
        if (pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
            for (const auto& sub : pt["pretokenizers"]) {
                if (sub.value("type", "") == "Split" && sub.contains("pattern") &&
                    sub["pattern"].is_object() && sub["pattern"].contains("Regex")) {
                    pat = sub["pattern"]["Regex"].get<std::string>();
                    break;
                }
            }
        }
    }
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    regex_ = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat.data()), pat.size(),
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
    if (regex_) {
        pcre2_jit_compile(regex_, PCRE2_JIT_COMPLETE);
    }

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    build_byte_level_tables(byte_to_utf8, utf8_to_byte);

    int32_t max_id = 0;
    if (root.contains("model") && root["model"].contains("vocab")) {
        for (auto it = root["model"]["vocab"].begin(); it != root["model"]["vocab"].end(); ++it) {
            int32_t id = it.value().get<int32_t>();
            if (id > max_id) max_id = id;
        }
    }
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            int32_t id = at.value("id", 0);
            if (id > max_id) max_id = id;
        }
    }

    id_to_piece_.assign(size_t(max_id + 1), "");
    is_special_.assign(size_t(max_id + 1), false);
    piece_to_id_.clear();
    merge_ranks_.clear();
    specials_.clear();

    if (root.contains("model") && root["model"].contains("vocab")) {
        for (auto it = root["model"]["vocab"].begin(); it != root["model"]["vocab"].end(); ++it) {
            const std::string& raw = it.key();
            int32_t id = it.value().get<int32_t>();
            if (id >= 0 && id <= max_id) {
                id_to_piece_[id] = byte_level_ ? decode_byte_level_piece(raw, utf8_to_byte) : raw;
                piece_to_id_[id_to_piece_[id]] = id;
            }
        }
    }

    if (root.contains("model") && root["model"].contains("merges") && root["model"]["merges"].is_array()) {
        int32_t rank = 0;
        for (const auto& m : root["model"]["merges"]) {
            std::string a, b;
            if (m.is_string()) {
                const std::string s = m.get<std::string>();
                size_t sp = s.find(' ');
                if (sp == std::string::npos) { ++rank; continue; }
                a = s.substr(0, sp);
                b = s.substr(sp + 1);
            } else if (m.is_array() && m.size() == 2) {
                a = m[0].get<std::string>();
                b = m[1].get<std::string>();
            } else {
                ++rank;
                continue;
            }
            if (byte_level_) {
                a = decode_byte_level_piece(a, utf8_to_byte);
                b = decode_byte_level_piece(b, utf8_to_byte);
            }
            std::string key;
            key.reserve(a.size() + 1 + b.size());
            key.append(a);
            key.push_back('\0');
            key.append(b);
            merge_ranks_[std::move(key)] = rank++;
        }
    }

    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            int32_t id = at.value("id", -1);
            std::string content = at.value("content", "");
            bool special = at.value("special", true);
            if (id >= 0 && id <= max_id && !content.empty()) {
                id_to_piece_[id] = content;
                is_special_[id] = special;
                piece_to_id_[content] = id;
                specials_.push_back({content, id});
                if (content == "<|content_model_end_sampling|>") eos_id_ = id;
                if (content == "<|endoftext|>") eot_id_ = id;
            }
        }
    }

    std::sort(specials_.begin(), specials_.end(), [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });
    std::printf("[Inkling2Tokenizer] Loaded %zu vocab entries (%zu specials, eos=%d)\n",
                id_to_piece_.size(), specials_.size(), eos_id_);
}

void Inkling2Tokenizer::bpe_encode_bytes(std::string_view bytes, std::vector<int32_t>& out) const {
    if (bytes.empty()) return;
    std::vector<std::string> parts;
    parts.reserve(bytes.size());
    for (char c : bytes) parts.emplace_back(1, c);

    while (parts.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = parts.size();
        std::string key;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            key.clear();
            key.append(parts[i]);
            key.push_back('\0');
            key.append(parts[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == parts.size()) break;
        parts[best_idx].append(parts[best_idx + 1]);
        parts.erase(parts.begin() + ptrdiff_t(best_idx + 1));
    }

    for (const auto& p : parts) {
        auto it = piece_to_id_.find(p);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Inkling2Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 16);
    std::unordered_map<std::string_view, std::vector<int32_t>> chunk_cache;
    chunk_cache.reserve(1024);
    std::vector<int32_t> tmp_ids;
    auto encode_chunk = [&](std::string_view sv) {
        if (sv.empty()) return;
        if (auto it = chunk_cache.find(sv); it != chunk_cache.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
        tmp_ids.clear();
        bpe_encode_bytes(sv, tmp_ids);
        out.insert(out.end(), tmp_ids.begin(), tmp_ids.end());
        if (chunk_cache.size() < 16384 && sv.size() <= 128) {
            chunk_cache.emplace(sv, tmp_ids);
        }
    };

    size_t pos = 0;
    size_t seg_start = 0;

    auto flush_seg = [&](size_t end) {
        if (end <= seg_start) return;
        std::string_view seg = text.substr(seg_start, end - seg_start);
        if (regex_) {
            pcre2_match_data* md = pcre2_match_data_create_from_pattern(regex_, nullptr);
            PCRE2_SIZE offset = 0;
            uint32_t match_opts = 0;
            while (offset < seg.size()) {
                int rc = pcre2_match(
                    regex_,
                    reinterpret_cast<PCRE2_SPTR>(seg.data()),
                    seg.size(),
                    offset,
                    match_opts,
                    md,
                    nullptr);
                if (rc > 0) match_opts = PCRE2_NO_UTF_CHECK;
                if (rc <= 0) {
                    encode_chunk(seg.substr(offset, 1));
                    offset += 1;
                    continue;
                }
                PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
                PCRE2_SIZE s = ov[0], e = ov[1];
                if (s > offset) {
                    encode_chunk(seg.substr(offset, s - offset));
                }
                if (e > s) {
                    encode_chunk(seg.substr(s, e - s));
                    offset = e;
                } else {
                    offset = s + 1;
                }
            }
            pcre2_match_data_free(md);
            return;
        }
        // Fallback: split on whitespace boundaries
        size_t i = 0;
        while (i < seg.size()) {
            size_t j = i + 1;
            while (j < seg.size() && seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\t') ++j;
            encode_chunk(seg.substr(i, j - i));
            i = j;
        }
    };

    while (pos < text.size()) {
        bool matched = false;
        if (allow_special && text[pos] == '<') {
            for (const auto& [sp, id] : specials_) {
                if (text.substr(pos).starts_with(sp)) {
                    flush_seg(pos);
                    out.push_back(id);
                    pos += sp.size();
                    seg_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    flush_seg(text.size());
    return out;
}

std::string Inkling2Tokenizer::decode_one(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || size_t(id) >= id_to_piece_.size()) return "";
    if (skip_special_tokens && is_special_[id]) return "";
    return id_to_piece_[id];
}

std::string Inkling2Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int32_t id : ids) out += decode_one(id, skip_special_tokens);
    return out;
}

} // namespace inkling2
} // namespace hf
