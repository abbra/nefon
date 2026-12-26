#pragma once
// Clean-room atomic tool-schema parser, compact [Tool Directory] builder, and BM25+MMR
// schema selector for large agentic system prompts (<tools>, OpenAI JSON, Anthropic, MCP, Gemini).
//
// Zero external dependencies (C++20 STL + photon_lexical_scorer.hpp).
// Runtime opt-out: NEFON_NO_ATOMIC_TOOLS=1.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "photon_lexical_scorer.hpp"

namespace hf {

inline bool atomic_tool_schema_enabled() {
    const char* s = std::getenv("NEFON_NO_ATOMIC_TOOLS");
    return (s == nullptr) || (std::strcmp(s, "1") != 0 && std::strcmp(s, "true") != 0);
}

struct ToolSchemaEntry {
    std::string name;
    std::string description;
    size_t byte_begin = 0; // inclusive byte offset in prompt_text
    size_t byte_end = 0;   // exclusive byte offset in prompt_text
    int tok_begin = -1;    // inclusive token offset (populated by map_tool_byte_spans_to_tokens)
    int tok_end = -1;      // exclusive token offset
};

namespace detail {

// Find matching closing '}' starting at `open_pos` (where text[open_pos] == '{'), respecting JSON strings/escapes.
inline size_t find_matching_brace(std::string_view text, size_t open_pos) {
    if (open_pos >= text.size() || text[open_pos] != '{') return std::string_view::npos;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = open_pos; i < text.size(); ++i) {
        const char c = text[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{') {
            ++depth;
        } else if (c == '}') {
            --depth;
            if (depth == 0) return i + 1;
        }
    }
    return std::string_view::npos;
}

// Extract the string value of a shallow JSON field `"key": "value"` inside an object slice.
inline std::string extract_json_string_field(std::string_view obj, std::string_view key, size_t max_len = 180) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = 0;
    while (pos < obj.size()) {
        pos = obj.find(needle, pos);
        if (pos == std::string_view::npos) return {};
        size_t p = pos + needle.size();
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p >= obj.size() || obj[p] != ':') {
            pos += needle.size();
            continue;
        }
        ++p;
        while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
        if (p >= obj.size() || obj[p] != '"') {
            pos += needle.size();
            continue;
        }
        ++p;
        std::string out;
        out.reserve(std::min<size_t>(max_len, 128));
        bool esc = false;
        while (p < obj.size()) {
            const char c = obj[p++];
            if (esc) {
                if (c == 'n' || c == 'r' || c == 't') {
                    if (!out.empty() && out.back() != ' ') out.push_back(' ');
                } else {
                    out.push_back(c);
                }
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                break;
            } else if (c == '\n' || c == '\r' || c == '\t') {
                if (!out.empty() && out.back() != ' ') out.push_back(' ');
            } else {
                out.push_back(c);
            }
            if (out.size() >= max_len) break;
        }
        return out;
    }
    return {};
}

// Check whether a JSON object looks like a tool/function schema definition (OpenAI, Anthropic, MCP, Gemini).
inline bool looks_like_tool_object(std::string_view obj) {
    if (obj.size() < 24) return false;
    const bool has_name = (obj.find("\"name\"") != std::string_view::npos);
    if (!has_name) return false;
    return (obj.find("\"parameters\"") != std::string_view::npos) ||
           (obj.find("\"input_schema\"") != std::string_view::npos) ||
           (obj.find("\"inputSchema\"") != std::string_view::npos) ||
           (obj.find("\"parametersJsonSchema\"") != std::string_view::npos) ||
           (obj.find("\"function\"") != std::string_view::npos);
}

// Extract top-level JSON tool objects inside a slice [base_off, base_off + slice.size()).
inline void scan_json_tool_objects(std::string_view slice, size_t base_off, std::vector<ToolSchemaEntry>& out) {
    size_t i = 0;
    bool in_str = false;
    bool esc = false;
    while (i < slice.size()) {
        const char c = slice[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            ++i;
            continue;
        }
        if (c == '"') {
            in_str = true;
            ++i;
            continue;
        }
        if (c == '{') {
            const size_t end = find_matching_brace(slice, i);
            if (end == std::string_view::npos) break;
            const std::string_view obj = slice.substr(i, end - i);
            // If this is a wrapper like {"function_declarations": [ ... ]}, descend into its body.
            const size_t fd_pos = obj.find("\"function_declarations\"");
            if (fd_pos != std::string_view::npos && fd_pos < 64) {
                scan_json_tool_objects(obj.substr(fd_pos + 23), base_off + i + fd_pos + 23, out);
                i = end;
                continue;
            }
            if (looks_like_tool_object(obj)) {
                std::string name;
                std::string desc;
                // OpenAI nested {"type": "function", "function": {"name": ..., "description": ...}}
                const size_t fn_pos = obj.find("\"function\"");
                if (fn_pos != std::string_view::npos) {
                    const size_t brace = obj.find('{', fn_pos + 10);
                    if (brace != std::string_view::npos) {
                        const size_t fn_end = find_matching_brace(obj, brace);
                        if (fn_end != std::string_view::npos) {
                            const std::string_view fn_obj = obj.substr(brace, fn_end - brace);
                            name = extract_json_string_field(fn_obj, "name", 96);
                            desc = extract_json_string_field(fn_obj, "description", 160);
                        }
                    }
                }
                if (name.empty()) {
                    name = extract_json_string_field(obj, "name", 96);
                    desc = extract_json_string_field(obj, "description", 160);
                }
                if (!name.empty()) {
                    ToolSchemaEntry e;
                    e.name = std::move(name);
                    e.description = std::move(desc);
                    e.byte_begin = base_off + i;
                    e.byte_end = base_off + end;
                    out.push_back(std::move(e));
                }
            }
            i = end;
            continue;
        }
        ++i;
    }
}

// Extract XML-wrapped tool blocks (`<function=name>...</function>` or `<tool>...</tool>`).
inline void scan_xml_tool_entries(std::string_view slice, size_t base_off, std::vector<ToolSchemaEntry>& out) {
    static constexpr const char* kEntryTags[][2] = {
        {"<function=", "</function>"},
        {"<function>", "</function>"},
        {"<tool>", "</tool>"},
        {"<|tool_declaration|>", "<|/tool_declaration|>"},
    };
    for (const auto& pair : kEntryTags) {
        const std::string_view open_tag = pair[0];
        const std::string_view close_tag = pair[1];
        size_t pos = 0;
        while (pos < slice.size()) {
            const size_t s = slice.find(open_tag, pos);
            if (s == std::string_view::npos) break;
            const size_t e = slice.find(close_tag, s + open_tag.size());
            if (e == std::string_view::npos) break;
            const size_t full_end = e + close_tag.size();
            const std::string_view entry_txt = slice.substr(s, full_end - s);

            std::string name;
            std::string desc;
            if (open_tag == "<function=") {
                const size_t gt = entry_txt.find('>', open_tag.size());
                if (gt != std::string_view::npos) {
                    name = std::string(entry_txt.substr(open_tag.size(), gt - open_tag.size()));
                }
                const size_t d0 = entry_txt.find("<description>");
                const size_t d1 = (d0 != std::string_view::npos) ? entry_txt.find("</description>", d0 + 13) : std::string_view::npos;
                if (d0 != std::string_view::npos && d1 != std::string_view::npos) {
                    desc = std::string(entry_txt.substr(d0 + 13, std::min<size_t>(160, d1 - (d0 + 13))));
                }
            } else {
                // Might contain JSON inside `<tool>{...}</tool>` or `<function>{...}</function>`
                name = extract_json_string_field(entry_txt, "name", 96);
                desc = extract_json_string_field(entry_txt, "description", 160);
                if (name.empty()) {
                    const size_t n0 = entry_txt.find("<name>");
                    const size_t n1 = (n0 != std::string_view::npos) ? entry_txt.find("</name>", n0 + 6) : std::string_view::npos;
                    if (n0 != std::string_view::npos && n1 != std::string_view::npos) {
                        name = std::string(entry_txt.substr(n0 + 6, std::min<size_t>(96, n1 - (n0 + 6))));
                    }
                }
            }

            if (!name.empty()) {
                ToolSchemaEntry entry;
                entry.name = std::move(name);
                entry.description = std::move(desc);
                entry.byte_begin = base_off + s;
                entry.byte_end = base_off + full_end;
                out.push_back(std::move(entry));
            }
            pos = full_end;
        }
    }
}

} // namespace detail

// Parse all atomic tool schema blocks in `prompt_text` (restricted to the first `max_scan_bytes`,
// which covers system/developer headers even on 1M-token prompts).
inline std::vector<ToolSchemaEntry> extract_tool_schemas_from_text(
    std::string_view prompt_text,
    size_t max_scan_bytes = 262144)
{
    std::vector<ToolSchemaEntry> out;
    if (prompt_text.size() < 64) return out;
    const std::string_view head = prompt_text.substr(0, std::min(prompt_text.size(), max_scan_bytes));

    // Fast pre-check so normal non-tool prompts exit in < 1 us.
    const bool maybe_tools =
        (head.find("<tools") != std::string_view::npos) ||
        (head.find("<tool_") != std::string_view::npos) ||
        (head.find("<functions") != std::string_view::npos) ||
        (head.find("<available_tools") != std::string_view::npos) ||
        (head.find("// Function schemas") != std::string_view::npos) ||
        (head.find("\"inputSchema\"") != std::string_view::npos) ||
        (head.find("\"input_schema\"") != std::string_view::npos) ||
        (head.find("\"parametersJsonSchema\"") != std::string_view::npos) ||
        (head.find("\"function_declarations\"") != std::string_view::npos) ||
        (head.find("\"parameters\"") != std::string_view::npos);
    if (!maybe_tools) return out;

    // 0. Scan Muse-Glimmer `// Function schemas` blocks (`name("desc"): {...}` lines).
    bool found_wrapper = false;
    if (const size_t fs_pos = head.find("// Function schemas"); fs_pos != std::string_view::npos) {
        size_t line_s = head.find('\n', fs_pos);
        size_t sec_end = head.find("\n\nHere are examples of how to call functions", fs_pos);
        if (sec_end == std::string_view::npos) sec_end = head.size();
        while (line_s != std::string_view::npos && line_s + 1 < sec_end) {
            ++line_s;
            size_t line_e = head.find('\n', line_s);
            if (line_e == std::string_view::npos || line_e > sec_end) line_e = sec_end;
            const std::string_view line = head.substr(line_s, line_e - line_s);
            if (line.empty()) {
                line_s = line_e;
                continue;
            }
            const size_t lp = line.find('(');
            const size_t brace = line.find('{', lp == std::string_view::npos ? 0 : lp);
            if (lp != std::string_view::npos && lp > 0 && lp <= 96 && brace != std::string_view::npos) {
                std::string_view nm = line.substr(0, lp);
                while (!nm.empty() && (nm.front() == ' ' || nm.front() == '\t')) nm.remove_prefix(1);
                while (!nm.empty() && (nm.back() == ' ' || nm.back() == '\t')) nm.remove_suffix(1);
                if (!nm.empty() && nm.find(' ') == std::string_view::npos) {
                    ToolSchemaEntry entry;
                    entry.name = std::string(nm);
                    entry.byte_begin = line_s;
                    entry.byte_end = line_e;
                    out.push_back(std::move(entry));
                    found_wrapper = true;
                }
            }
            line_s = line_e;
        }
    }

    // 1. Scan recognized XML container wrappers first so we keep exact wrapper boundaries.
    static constexpr const char* kWrappers[][2] = {
        {"<tools>", "</tools>"},
        {"<tool_definitions>", "</tool_definitions>"},
        {"<functions>", "</functions>"},
        {"<available_tools>", "</available_tools>"},
        {"<tool_declarations>", "</tool_declarations>"},
    };
    for (const auto& pair : kWrappers) {
        const std::string_view otag = pair[0];
        const std::string_view ctag = pair[1];
        size_t pos = 0;
        while (pos < head.size()) {
            const size_t s = head.find(otag, pos);
            if (s == std::string_view::npos) break;
            const size_t body_s = s + otag.size();
            const size_t e = head.find(ctag, body_s);
            if (e == std::string_view::npos) break;
            found_wrapper = true;
            const std::string_view body = head.substr(body_s, e - body_s);
            const size_t before = out.size();
            detail::scan_xml_tool_entries(body, body_s, out);
            if (out.size() == before) {
                detail::scan_json_tool_objects(body, body_s, out);
            }
            pos = e + ctag.size();
        }
    }

    // 2. Fallback: raw JSON arrays / MCP / Gemini tool schemas without XML wrappers.
    if (!found_wrapper || out.empty()) {
        detail::scan_json_tool_objects(head, 0, out);
    }

    // Deduplicate overlapping spans (keep earliest/outermost) and sort by byte_begin.
    std::sort(out.begin(), out.end(), [](const ToolSchemaEntry& a, const ToolSchemaEntry& b) {
        if (a.byte_begin != b.byte_begin) return a.byte_begin < b.byte_begin;
        return a.byte_end > b.byte_end;
    });
    std::vector<ToolSchemaEntry> dedup;
    dedup.reserve(out.size());
    for (auto& e : out) {
        if (!dedup.empty() && e.byte_begin < dedup.back().byte_end) continue;
        dedup.push_back(std::move(e));
    }
    return dedup;
}

// Format a compact one-line-per-tool [Tool Directory] suitable for pinning inside a small anchor.
inline std::string format_tool_directory(
    const std::vector<ToolSchemaEntry>& schemas,
    size_t max_chars = 1024)
{
    if (schemas.empty() || max_chars < 32) return {};
    std::string out = "Available tools:\n";
    for (const auto& s : schemas) {
        std::string line = "- " + s.name;
        if (!s.description.empty()) {
            const size_t desc_cap = 72;
            line += ": ";
            line.append(s.description, 0, std::min(desc_cap, s.description.size()));
            if (s.description.size() > desc_cap) line += "...";
        }
        line.push_back('\n');
        if (out.size() + line.size() > max_chars) break;
        out += line;
    }
    return out;
}

// Select top-K tool schemas relevant to `query_text` using shared Okapi BM25 + identifier splitting + MMR.
inline std::vector<int> select_relevant_tool_schemas(
    const std::vector<ToolSchemaEntry>& schemas,
    std::string_view prompt_text,
    std::string_view query_text,
    int max_schemas = 4,
    size_t max_chars = 8192)
{
    if (schemas.empty() || query_text.empty() || max_schemas <= 0) return {};
    std::vector<std::string_view> docs;
    docs.reserve(schemas.size());
    for (const auto& s : schemas) {
        if (s.byte_begin < s.byte_end && s.byte_end <= prompt_text.size()) {
            docs.push_back(prompt_text.substr(s.byte_begin, s.byte_end - s.byte_begin));
        } else {
            docs.push_back(s.name);
        }
    }
    LexicalScoreConfig cfg;
    cfg.bm25_k1 = 1.2f;
    cfg.bm25_b = 0.50f; // gentle length norm so verbose schemas with rich parameter docs aren't over-penalized
    cfg.mmr_lambda = 0.85f;
    cfg.rare_entity_df_cap = 2;
    cfg.max_starved_lifts = std::max(1, max_schemas / 2);

    const auto ranked = select_texts_bm25_mmr(docs, query_text, max_schemas * 2, cfg);
    std::vector<int> chosen;
    chosen.reserve(static_cast<size_t>(max_schemas));
    size_t acc_chars = 0;
    for (int idx : ranked) {
        if (static_cast<int>(chosen.size()) >= max_schemas) break;
        const size_t sz = (schemas[idx].byte_end > schemas[idx].byte_begin)
            ? (schemas[idx].byte_end - schemas[idx].byte_begin)
            : schemas[idx].name.size();
        if (!chosen.empty() && acc_chars + sz > max_chars) continue;
        chosen.push_back(idx);
        acc_chars += sz;
    }
    return chosen;
}

// Map selected byte spans [byte_begin, byte_end) in `prompt_text` into token spans [tok_begin, tok_end).
// If `tok_byte_len_fn` is provided, computes exact prefix byte offsets; otherwise uses proportional
// mapping with a conservative +/- pad_tokens safety margin so no JSON schema is ever clipped.
inline void map_tool_byte_spans_to_tokens(
    std::string_view prompt_text,
    int total_tokens,
    std::vector<ToolSchemaEntry>& schemas,
    const std::function<int(int)>& tok_byte_len_fn = {},
    int pad_tokens = 12)
{
    if (schemas.empty() || total_tokens <= 0 || prompt_text.empty()) return;
    if (tok_byte_len_fn) {
        size_t max_b = 0;
        for (const auto& s : schemas) max_b = std::max(max_b, s.byte_end);
        std::vector<size_t> cum_bytes;
        cum_bytes.reserve(static_cast<size_t>(total_tokens) + 1);
        cum_bytes.push_back(0);
        size_t acc = 0;
        for (int t = 0; t < total_tokens; ++t) {
            acc += static_cast<size_t>(std::max(0, tok_byte_len_fn(t)));
            cum_bytes.push_back(acc);
            if (acc >= max_b) break;
        }
        const int mapped_toks = static_cast<int>(cum_bytes.size()) - 1;
        for (auto& s : schemas) {
            auto it0 = std::upper_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_begin);
            int tb = static_cast<int>(it0 - cum_bytes.begin()) - 1;
            tb = std::clamp(tb, 0, std::max(0, mapped_toks - 1));
            auto it1 = std::lower_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_end);
            int te = static_cast<int>(it1 - cum_bytes.begin());
            te = std::clamp(te, tb + 1, total_tokens);
            s.tok_begin = tb;
            s.tok_end = te;
        }
        return;
    }

    const double tok_per_byte = static_cast<double>(total_tokens) / static_cast<double>(prompt_text.size());
    for (auto& s : schemas) {
        const int tb = std::max(0, static_cast<int>(std::floor(static_cast<double>(s.byte_begin) * tok_per_byte)) - pad_tokens);
        const int te = std::min(total_tokens, static_cast<int>(std::ceil(static_cast<double>(s.byte_end) * tok_per_byte)) + pad_tokens);
        s.tok_begin = tb;
        s.tok_end = std::max(tb + 1, te);
    }
}

// High-level helper for HTTP servers: detect atomic tool schemas overflowing past `front_exact_tokens`,
// select the ones relevant to the active user turn tail, and return sorted merged exact [tok_begin, tok_end) ranges.
inline std::vector<std::pair<int, int>> build_atomic_tool_pin_ranges(
    std::string_view prompt_text,
    int total_tokens,
    int front_exact_tokens = 512,
    int max_schemas = 4,
    int max_pin_tokens = 2048,
    const std::function<int(int)>& tok_byte_len_fn = {})
{
    if (!atomic_tool_schema_enabled() || total_tokens <= front_exact_tokens + 256 || prompt_text.size() < 2048) {
        return {};
    }
    auto schemas = extract_tool_schemas_from_text(prompt_text);
    if (schemas.empty()) return {};

    map_tool_byte_spans_to_tokens(prompt_text, total_tokens, schemas, tok_byte_len_fn);

    // Only activate when tool schemas actually overflow past the front exact anchor!
    bool any_overflow = false;
    for (const auto& s : schemas) {
        if (s.tok_end > front_exact_tokens) {
            any_overflow = true;
            break;
        }
    }
    if (!any_overflow) return {};

    // Extract active turn query from the trailing ~2 KB of prompt_text
    const size_t q_bytes = std::min<size_t>(2048, prompt_text.size());
    const std::string_view query_tail = prompt_text.substr(prompt_text.size() - q_bytes);

    const auto picked = select_relevant_tool_schemas(schemas, prompt_text, query_tail, max_schemas);
    if (picked.empty()) return {};

    std::vector<std::pair<int, int>> raw_ranges;
    raw_ranges.reserve(picked.size());
    int tok_acc = 0;
    for (int idx : picked) {
        const auto& s = schemas[idx];
        if (s.tok_end <= front_exact_tokens || s.tok_begin < 0) continue;
        const int a = std::max(front_exact_tokens, s.tok_begin);
        const int b = std::min(total_tokens, s.tok_end);
        if (b <= a) continue;
        if (!raw_ranges.empty() && tok_acc + (b - a) > max_pin_tokens) continue;
        raw_ranges.emplace_back(a, b);
        tok_acc += (b - a);
    }
    if (raw_ranges.empty()) return {};

    std::sort(raw_ranges.begin(), raw_ranges.end());
    std::vector<std::pair<int, int>> merged;
    merged.reserve(raw_ranges.size());
    for (const auto& iv : raw_ranges) {
        if (!merged.empty() && iv.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, iv.second);
        } else {
            merged.push_back(iv);
        }
    }
    return merged;
}

// Format a compact system-framed Muse-Glimmer tool-calling recall block suitable for permanent
// pinning in the Fixed-Frame `[recalled]` band so every declared tool name, parameter signature,
// and `<atem:function_calls>` protocol remains verbatim even past 100K+ tokens.
// IMPORTANT: strictly preserves Muse-Glimmer's native `name(): {"type":"object","properties":{...}}`
// schema syntax and `<atem:function_calls>` invocation example so the model never mimics invented syntax.
inline std::string format_muse_glimmer_tool_recall_block(
    const std::vector<ToolSchemaEntry>& schemas,
    std::string_view source_text,
    size_t max_chars = 2400)
{
    if (schemas.empty() || max_chars < 320) return {};
    std::string out;
    out.reserve(std::min(max_chars + 128, size_t(4096)));
    out += "<|start|>system<|message|>In this environment you have access to a set of tools.\n"
           "Invoke a function by writing a \"<atem:function_calls>\" block:\n"
           "to=" + schemas[0].name + "\n\n"
           "<atem:function_calls>\n<atem:invoke name=\"" + schemas[0].name + "\">\n"
           "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
           "</atem:invoke>\n</atem:function_calls>\n\n"
           "// Function schemas\n";

    std::string footer = "\n# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., " +
                         schemas[0].name + ")\", \"user\".<|eot|>";
    const size_t body_budget = (max_chars > footer.size() + 64) ? (max_chars - footer.size()) : max_chars;

    size_t raw_total = 0;
    for (const auto& s : schemas) {
        if (s.byte_end > s.byte_begin && s.byte_end <= source_text.size()) {
            raw_total += (s.byte_end - s.byte_begin) + 1;
        }
    }
    const bool use_raw = (out.size() + raw_total <= body_budget);

    auto extract_param_names = [](std::string_view entry_sv) -> std::vector<std::string> {
        std::vector<std::string> res;
        const size_t ppos = entry_sv.find("\"properties\"");
        if (ppos == std::string_view::npos) return res;
        const size_t ob = entry_sv.find('{', ppos);
        if (ob == std::string_view::npos) return res;
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (size_t i = ob; i < entry_sv.size(); ++i) {
            const char c = entry_sv[i];
            if (in_str) {
                if (esc) { esc = false; continue; }
                if (c == '\\') { esc = true; continue; }
                if (c == '"') { in_str = false; }
                continue;
            }
            if (c == '{') {
                ++depth;
            } else if (c == '}') {
                --depth;
                if (depth <= 0) break;
            } else if (c == '"' && depth == 1) {
                const size_t ks = i + 1;
                size_t ke = ks;
                bool ke_esc = false;
                while (ke < entry_sv.size()) {
                    if (ke_esc) { ke_esc = false; ++ke; continue; }
                    if (entry_sv[ke] == '\\') { ke_esc = true; ++ke; continue; }
                    if (entry_sv[ke] == '"') break;
                    ++ke;
                }
                size_t after = ke + 1;
                while (after < entry_sv.size() && (entry_sv[after] == ' ' || entry_sv[after] == '\t')) ++after;
                if (after < entry_sv.size() && entry_sv[after] == ':' && ke > ks) {
                    res.emplace_back(entry_sv.data() + ks, ke - ks);
                }
                i = ke;
            }
        }
        return res;
    };

    for (const auto& s : schemas) {
        std::string line;
        if (use_raw && s.byte_end > s.byte_begin && s.byte_end <= source_text.size()) {
            line.assign(source_text.data() + s.byte_begin, s.byte_end - s.byte_begin);
            line += '\n';
        } else {
            std::string_view sv = (s.byte_end > s.byte_begin && s.byte_end <= source_text.size())
                ? source_text.substr(s.byte_begin, s.byte_end - s.byte_begin)
                : std::string_view{};
            const auto pnames = extract_param_names(sv);
            // Native Muse-Glimmer JSONSchema signature: `name(): {"type":"object","properties":{"p":{}}}`
            line = s.name + "(): {\"type\":\"object\",\"properties\":{";
            for (size_t pi = 0; pi < pnames.size(); ++pi) {
                if (pi > 0) line += ',';
                line += '"';
                line += pnames[pi];
                line += "\":{}";
            }
            line += "}}\n";
        }
        if (out.size() + line.size() > body_budget) break;
        out += line;
    }
    out += footer;
    return out;
}

// Token-array entry point for servers that only hold `prompt_ids` + `decode_one(tok)`.
// Fast-exits on non-tool prompts once the first system turn closes (`<|eot|>` / `<|im_end|>`)
// or after probing up to `max_scan_tokens` (so large 15K-25K agent system prompts whose
// `// Function schemas` appear at the end of the system message are always detected).
template <typename IntT, typename DecodeOneFn>
inline std::vector<std::pair<int, int>> build_atomic_tool_pin_ranges_from_tokens(
    const IntT* prompt_ids,
    int total_tokens,
    DecodeOneFn&& decode_one,
    int front_exact_tokens = 512,
    int max_schemas = 4,
    int max_pin_tokens = 2048,
    int max_scan_tokens = 49152)
{
    if (!atomic_tool_schema_enabled() || !prompt_ids || total_tokens <= front_exact_tokens + 256) {
        return {};
    }
    const int scan_lim = std::min(total_tokens, max_scan_tokens);
    std::string head_text;
    head_text.reserve(static_cast<size_t>(std::min(scan_lim, 8192)) * 5);
    std::vector<size_t> cum_bytes;
    cum_bytes.reserve(static_cast<size_t>(scan_lim) + 1);
    cum_bytes.push_back(0);

    static constexpr const char* kCloseTags[] = {
        "</tools>", "</tool_definitions>", "</functions>", "</available_tools>", "</tool_declarations>",
        "Here are examples of how to call functions"
    };
    auto has_tool_marker = [](const std::string& s) {
        return (s.find("<tools") != std::string::npos) ||
               (s.find("<tool_") != std::string::npos) ||
               (s.find("<functions") != std::string::npos) ||
               (s.find("<available_tools") != std::string::npos) ||
               (s.find("// Function schemas") != std::string::npos) ||
               (s.find("\"inputSchema\"") != std::string::npos) ||
               (s.find("\"input_schema\"") != std::string::npos) ||
               (s.find("\"parametersJsonSchema\"") != std::string::npos) ||
               (s.find("\"function_declarations\"") != std::string::npos) ||
               (s.find("\"parameters\"") != std::string::npos);
    };
    auto has_open_wrapper = [](const std::string& s) {
        return (s.find("<tools>") != std::string::npos) ||
               (s.find("<tool_definitions>") != std::string::npos) ||
               (s.find("<functions>") != std::string::npos) ||
               (s.find("<available_tools>") != std::string::npos) ||
               (s.find("<tool_declarations>") != std::string::npos) ||
               (s.find("// Function schemas") != std::string::npos);
    };
    auto has_close_wrapper = [](const std::string& s) {
        for (const char* ct : kCloseTags) {
            if (s.find(ct) != std::string::npos) return true;
        }
        return false;
    };

    bool maybe_tools = false;
    bool open_seen = false;
    for (int t = 0; t < scan_lim; ++t) {
        const std::string piece = decode_one(prompt_ids[t]);
        head_text += piece;
        cum_bytes.push_back(head_text.size());
        // Fast-exit at end of system message if no tool declarations were seen, or right after wrapper closes.
        if (piece.find("<|eot|>") != std::string::npos || piece.find("<|im_end|>") != std::string::npos) {
            if (!maybe_tools) maybe_tools = has_tool_marker(head_text);
            break;
        }
        if ((t & 255) == 255) {
            if (!maybe_tools) maybe_tools = has_tool_marker(head_text);
            if (maybe_tools && !open_seen) open_seen = has_open_wrapper(head_text);
            if (open_seen && has_close_wrapper(head_text)) break;
        }
    }
    if (!maybe_tools) maybe_tools = has_tool_marker(head_text);
    if (!maybe_tools) return {};

    auto schemas = extract_tool_schemas_from_text(head_text, head_text.size());
    if (schemas.empty()) return {};

    // Exact monotonic mapping from byte_begin/byte_end -> tok_begin/tok_end via cum_bytes
    const int mapped_toks = static_cast<int>(cum_bytes.size()) - 1;
    bool any_overflow = false;
    for (auto& s : schemas) {
        auto it0 = std::upper_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_begin);
        int tb = std::clamp(static_cast<int>(it0 - cum_bytes.begin()) - 1, 0, std::max(0, mapped_toks - 1));
        auto it1 = std::lower_bound(cum_bytes.begin(), cum_bytes.end(), s.byte_end);
        int te = std::clamp(static_cast<int>(it1 - cum_bytes.begin()), tb + 1, total_tokens);
        s.tok_begin = tb;
        s.tok_end = te;
        if (te > front_exact_tokens) any_overflow = true;
    }
    if (!any_overflow) return {};

    // Decode trailing ~512 tokens as the active turn query
    const int q_take = std::min(total_tokens, 512);
    std::string query_tail;
    query_tail.reserve(static_cast<size_t>(q_take) * 5);
    for (int t = total_tokens - q_take; t < total_tokens; ++t) {
        query_tail += decode_one(prompt_ids[t]);
    }

    const auto picked = select_relevant_tool_schemas(schemas, head_text, query_tail, max_schemas);
    if (picked.empty()) return {};

    std::vector<std::pair<int, int>> raw_ranges;
    raw_ranges.reserve(picked.size());
    int tok_acc = 0;
    for (int idx : picked) {
        const auto& s = schemas[idx];
        if (s.tok_end <= front_exact_tokens || s.tok_begin < 0) continue;
        const int a = std::max(front_exact_tokens, s.tok_begin);
        const int b = std::min(total_tokens, s.tok_end);
        if (b <= a) continue;
        if (!raw_ranges.empty() && tok_acc + (b - a) > max_pin_tokens) continue;
        raw_ranges.emplace_back(a, b);
        tok_acc += (b - a);
    }
    if (raw_ranges.empty()) return {};

    std::sort(raw_ranges.begin(), raw_ranges.end());
    std::vector<std::pair<int, int>> merged;
    merged.reserve(raw_ranges.size());
    for (const auto& iv : raw_ranges) {
        if (!merged.empty() && iv.first <= merged.back().second) {
            merged.back().second = std::max(merged.back().second, iv.second);
        } else {
            merged.push_back(iv);
        }
    }
    return merged;
}

} // namespace hf
