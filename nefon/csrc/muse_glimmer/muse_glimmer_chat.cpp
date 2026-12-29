#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "muse_glimmer_chat.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace hf {
namespace muse_glimmer {

namespace {

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string esc_text(std::string_view sv) {
    std::string s(sv);
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    s = replace_all(std::move(s), "<video>", "< video>");
    return s;
}

std::string esc_header(std::string_view sv) {
    std::string s = esc_text(sv);
    for (char& c : s) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return s;
}

std::string esc_attr(std::string_view sv) {
    std::string s = esc_header(sv);
    s = replace_all(std::move(s), "&", "&amp;");
    s = replace_all(std::move(s), "\"", "&quot;");
    s = replace_all(std::move(s), "'", "&#39;");
    s = replace_all(std::move(s), "<", "&lt;");
    s = replace_all(std::move(s), ">", "&gt;");
    return s;
}

std::string render_content(const nlohmann::json& content) {
    if (content.is_string()) {
        return esc_text(content.get<std::string>());
    }
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content) {
            if (!part.is_object()) continue;
            const std::string ptype = part.value("type", "");
            if (ptype == "image" || ptype == "input_image" || ptype == "image_url") {
                out += "<|patch|>";
            } else if (ptype == "video" || ptype == "input_video" || ptype == "video_url") {
                out += "<|video|>";
            } else if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                out += esc_text(part.value("text", ""));
            }
        }
        return out;
    }
    return {};
}

std::string render_atem(const nlohmann::json& tc) {
    const auto& fn = tc.contains("function") ? tc["function"] : tc;
    const std::string name = fn.value("name", "");
    nlohmann::json args = nlohmann::json::object();
    if (fn.contains("arguments")) {
        if (fn["arguments"].is_string()) {
            try {
                args = nlohmann::json::parse(fn["arguments"].get<std::string>());
            } catch (...) {
                args = nlohmann::json::object();
            }
        } else if (fn["arguments"].is_object()) {
            args = fn["arguments"];
        }
    }
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(name) + "\">\n";
    for (auto it = args.begin(); it != args.end(); ++it) {
        out += "<atem:parameter name=\"" + esc_attr(it.key()) + "\">";
        const auto& v = it.value();
        if (v.is_boolean()) {
            out += (v.get<bool>() ? "true" : "false");
        } else if (v.is_null()) {
            out += "null";
        } else if (v.is_object() || v.is_array()) {
            out += esc_text(v.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        } else if (v.is_string()) {
            out += esc_text(v.get<std::string>());
        } else {
            out += esc_text(v.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        }
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string fn_line(const std::string& name, const nlohmann::json& fn) {
    const std::string desc = fn.value("description", "");
    nlohmann::json params = nlohmann::json::object();
    if (fn.contains("parameters") && fn["parameters"].is_object()) {
        params = fn["parameters"];
    } else if (fn.contains("input_schema") && fn["input_schema"].is_object()) {
        params = fn["input_schema"];
    }
    if (params.empty()) {
        params = {{"type", "object"}, {"properties", nlohmann::json::object()}};
    }
    if (!params.contains("additionalProperties")) {
        params["additionalProperties"] = false;
    }
    std::string out = "\n" + esc_text(name) + "(";
    if (!desc.empty()) {
        out += esc_text(nlohmann::json(desc).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    }
    out += "): " + esc_text(params.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
    return out;
}

std::string render_tool_defs(const nlohmann::json& tools) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    out += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta = "\n{\"name\": \"\", \"description\": \"\"}";
    std::string fns;
    for (const auto& tool : tools) {
        const auto& fn = tool.contains("function") ? tool["function"] : tool;
        const std::string name = fn.value("name", "");
        if (!name.empty()) {
            fns += fn_line(name, fn);
        }
    }
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string render_valid_recipients(const nlohmann::json& tools) {
    std::vector<std::string> recipients;
    std::string out = "Use the appropriate recipient for each message:\n\n";
    recipients.push_back("\"self\"");
    out += "- \"self\": private reasoning and tool planning.\n";
    recipients.push_back("\"commentary\"");
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (tools.is_array() && !tools.empty()) {
        std::string first_name;
        for (const auto& tool : tools) {
            const auto& fn = tool.contains("function") ? tool["function"] : tool;
            first_name = fn.value("name", "");
            if (!first_name.empty()) break;
        }
        if (!first_name.empty()) {
            recipients.push_back("\"" + esc_header("[func_name] (e.g., " + first_name + ")") + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return s;
}

int map_reasoning_effort(const std::string& effort) {
    const std::string e = to_lower_ascii(effort);
    if (e == "none" || e == "off" || e == "0" || e == "disabled") return 0;
    if (e == "low") return 8;
    if (e == "medium") return 32;
    if (e == "high") return 256;
    return 512; // xhigh (default)
}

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

std::string unescape_xml_attr(std::string_view sv) {
    std::string s(sv);
    s = replace_all(std::move(s), "&quot;", "\"");
    s = replace_all(std::move(s), "&#39;", "'");
    s = replace_all(std::move(s), "&lt;", "<");
    s = replace_all(std::move(s), "&gt;", ">");
    s = replace_all(std::move(s), "&amp;", "&");
    return s;
}

std::string extract_xml_attr(std::string_view tag, std::string_view attr_name) {
    size_t pos = 0;
    while (pos < tag.size()) {
        size_t found = tag.find(attr_name, pos);
        if (found == std::string_view::npos) return "";
        if (found > 0 && tag[found - 1] != ' ' && tag[found - 1] != '\t' &&
            tag[found - 1] != '\n' && tag[found - 1] != '\r') {
            pos = found + attr_name.size();
            continue;
        }
        size_t p = found + attr_name.size();
        while (p < tag.size() && (tag[p] == ' ' || tag[p] == '\t' || tag[p] == '\n' || tag[p] == '\r')) ++p;
        if (p >= tag.size() || tag[p] != '=') {
            pos = found + attr_name.size();
            continue;
        }
        ++p;
        while (p < tag.size() && (tag[p] == ' ' || tag[p] == '\t' || tag[p] == '\n' || tag[p] == '\r')) ++p;
        if (p >= tag.size() || (tag[p] != '"' && tag[p] != '\'')) {
            pos = found + attr_name.size();
            continue;
        }
        char quote = tag[p++];
        size_t q_end = tag.find(quote, p);
        if (q_end == std::string_view::npos) return "";
        return unescape_xml_attr(tag.substr(p, q_end - p));
    }
    return "";
}

void parse_atem_params(std::string_view inv_body, nlohmann::json& args) {
    size_t ppos = 0;
    while (ppos < inv_body.size()) {
        size_t ps_atem = inv_body.find("<atem:parameter", ppos);
        size_t ps_plain = inv_body.find("<parameter", ppos);
        size_t ps = std::min(ps_atem, ps_plain);
        if (ps == std::string_view::npos) break;

        const bool is_atem = (ps == ps_atem);
        const std::string_view close_tag = is_atem ? std::string_view("</atem:parameter>") : std::string_view("</parameter>");

        size_t pe = inv_body.find('>', ps);
        if (pe == std::string_view::npos) break;

        std::string_view ptag = inv_body.substr(ps, pe - ps);
        const bool self_closing = (!ptag.empty() && ptag.back() == '/');
        std::string param_name = extract_xml_attr(ptag, "name");

        size_t pc = std::string_view::npos;
        std::string val_str;
        if (self_closing) {
            val_str = extract_xml_attr(ptag, "value");
            ppos = pe + 1;
        } else {
            pc = inv_body.find(close_tag, pe + 1);
            if (pc == std::string_view::npos && is_atem) {
                // Fallback if model closed <atem:parameter> with </parameter>
                size_t pc_plain = inv_body.find("</parameter>", pe + 1);
                if (pc_plain != std::string_view::npos) {
                    val_str = std::string(inv_body.substr(pe + 1, pc_plain - (pe + 1)));
                    ppos = pc_plain + 12;
                } else {
                    val_str = std::string(inv_body.substr(pe + 1));
                    ppos = inv_body.size();
                }
            } else if (pc == std::string_view::npos) {
                val_str = std::string(inv_body.substr(pe + 1));
                ppos = inv_body.size();
            } else {
                val_str = std::string(inv_body.substr(pe + 1, pc - (pe + 1)));
                ppos = pc + close_tag.size();
            }
        }

        if (!param_name.empty()) {
            if (val_str == "true") {
                args[param_name] = true;
            } else if (val_str == "false") {
                args[param_name] = false;
            } else if (val_str == "null") {
                args[param_name] = nullptr;
            } else if (!val_str.empty() && (val_str.front() == '{' || val_str.front() == '[')) {
                try {
                    args[param_name] = nlohmann::json::parse(val_str);
                } catch (...) {
                    args[param_name] = val_str;
                }
            } else {
                args[param_name] = val_str;
            }
        }
    }
}

void parse_atem_calls(std::string_view body, nlohmann::json& tool_calls_out, std::string_view default_fn_name = "") {
    static std::atomic<uint64_t> g_call_seq{0};
    size_t pos = 0;
    bool found_invoke = false;
    while (true) {
        size_t inv_pos = body.find("<atem:invoke", pos);
        if (inv_pos == std::string_view::npos) break;
        size_t tag_end = body.find('>', inv_pos);
        if (tag_end == std::string_view::npos) break;
        found_invoke = true;

        std::string_view tag = body.substr(inv_pos, tag_end - inv_pos);
        std::string fn_name = extract_xml_attr(tag, "name");
        if (fn_name.empty() && !default_fn_name.empty()) {
            fn_name = std::string(default_fn_name);
        }

        size_t inv_close = body.find("</atem:invoke>", tag_end);
        std::string_view inv_body = (inv_close == std::string_view::npos)
            ? body.substr(tag_end + 1)
            : body.substr(tag_end + 1, inv_close - (tag_end + 1));

        nlohmann::json args = nlohmann::json::object();
        parse_atem_params(inv_body, args);

        if (!fn_name.empty()) {
            uint64_t seq = ++g_call_seq;
            tool_calls_out.push_back({
                {"id", "call_muse_" + std::to_string(seq)},
                {"type", "function"},
                {"function", {{"name", fn_name}, {"arguments", args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)}}}
            });
        }

        if (inv_close == std::string_view::npos) break;
        pos = inv_close + 14; // strlen("</atem:invoke>")
    }

    if (!found_invoke && !default_fn_name.empty()) {
        nlohmann::json args = nlohmann::json::object();
        parse_atem_params(body, args);
        if (!args.empty()) {
            uint64_t seq = ++g_call_seq;
            tool_calls_out.push_back({
                {"id", "call_muse_" + std::to_string(seq)},
                {"type", "function"},
                {"function", {{"name", std::string(default_fn_name)}, {"arguments", args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)}}}
            });
        }
    }
}

} // namespace

std::string format_muse_glimmer_chat_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const std::string& reasoning_effort,
    bool add_generation_prompt)
{
    std::string out = "<|begin_of_text|>";

    std::string instructions;
    size_t start_idx = 0;
    if (messages.is_array() && !messages.empty()) {
        const std::string r0 = messages[0].value("role", "");
        if (r0 == "system" || r0 == "developer") {
            instructions = render_content(messages[0].value("content", nlohmann::json("")));
            instructions = replace_all(std::move(instructions), "Reasoning effort", "Reasoning strength");
            instructions = replace_all(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
            instructions = replace_all(std::move(instructions), "reasoning effort", "reasoning strength");
            instructions = replace_all(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
            start_idx = 1;
        }
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!instructions.empty()) {
        sys_parts.push_back(instructions);
    }
    if (tools.is_array() && !tools.empty()) {
        sys_parts.push_back(render_tool_defs(tools));
    }
    if (to_lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(map_reasoning_effort(reasoning_effort)) + ".");
    }
    sys_parts.push_back(render_valid_recipients(tools));

    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";

    if (messages.is_array()) {
        const size_t n = messages.size();
        for (size_t i = start_idx; i < n; ++i) {
            const auto& msg = messages[i];
            const std::string role = msg.value("role", "user");
            const bool same_next = (i + 1 < n && messages[i + 1].value("role", "") == role);
            const char* end_tok = same_next ? "<|eom|>" : "<|eot|>";

            if (role == "system" || role == "developer") {
                out += "<|start|>" + role + "<|message|>" +
                       render_content(msg.value("content", nlohmann::json(""))) + "<|eot|>";
            } else if (role == "user") {
                out += "<|start|>user<|message|>" +
                       render_content(msg.value("content", nlohmann::json(""))) + "<|eot|>";
            } else if (role == "tool") {
                std::string tname = msg.value("name", "");
                if (tname.empty()) {
                    const std::string tcid = msg.value("tool_call_id", "");
                    for (size_t j = 0; j < n; ++j) {
                        if (messages[j].contains("tool_calls") && messages[j]["tool_calls"].is_array()) {
                            for (const auto& tc : messages[j]["tool_calls"]) {
                                if (!tcid.empty() && tc.value("id", "") == tcid && tc.contains("function")) {
                                    tname = tc["function"].value("name", "");
                                }
                            }
                        }
                    }
                    if (tname.empty()) tname = tcid;
                }
                out += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" +
                       esc_attr(tname) + "\">\n" +
                       render_content(msg.value("content", nlohmann::json(""))) +
                       "\n</tool_output><|eot|>";
            } else if (role == "assistant") {
                std::string reasoning;
                if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
                    reasoning = msg["reasoning_content"].get<std::string>();
                } else if (msg.contains("reasoning") && msg["reasoning"].is_string()) {
                    reasoning = msg["reasoning"].get<std::string>();
                }
                if (!reasoning.empty()) {
                    out += "<|start|>assistant to=self<|message|>" + esc_text(reasoning) + "<|eom|>";
                }
                const std::string body = msg.contains("content") ? render_content(msg["content"]) : "";
                if (msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty()) {
                    if (!body.empty()) {
                        out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                    }
                    const auto& tcs = msg["tool_calls"];
                    for (size_t k = 0; k < tcs.size(); ++k) {
                        const auto& tc = tcs[k];
                        const std::string fn_name = tc.contains("function") ? tc["function"].value("name", "") : "";
                        const char* tc_end = (k + 1 == tcs.size()) ? end_tok : "<|eom|>";
                        out += "<|start|>assistant to=" + esc_header(fn_name) + "<|message|>" +
                               render_atem(tc) + tc_end;
                    }
                } else if (!body.empty() || reasoning.empty()) {
                    std::string recipient = msg.value("recipient", "user");
                    if (recipient.empty()) recipient = "user";
                    const bool end_turn = (recipient == "user");
                    out += "<|start|>assistant to=" + esc_header(recipient) + "<|message|>" +
                           body + (end_turn ? "<|eot|>" : "<|eom|>");
                }
            }
        }
    }

    if (add_generation_prompt) {
        out += "<|start|>assistant";
    }
    return out;
}

ParsedMuseGlimmerResponse parse_muse_glimmer_response(std::string_view raw_text) {
    ParsedMuseGlimmerResponse res;
    static constexpr std::string_view kStartAsst = "<|start|>assistant";
    static constexpr std::string_view kMsgTag = "<|message|>";
    static constexpr std::string_view kEom = "<|eom|>";
    static constexpr std::string_view kEot = "<|eot|>";
    static constexpr std::string_view kEndOfText = "<|end_of_text|>";

    size_t pos = 0;
    bool parsed_any = false;

    while (pos < raw_text.size()) {
        while (pos < raw_text.size() && (raw_text[pos] == ' ' || raw_text[pos] == '\n' || raw_text[pos] == '\r')) {
            ++pos;
        }
        if (pos >= raw_text.size()) break;

        if (raw_text.substr(pos).starts_with(kStartAsst)) {
            pos += kStartAsst.size();
            while (pos < raw_text.size() && raw_text[pos] == ' ') ++pos;
        }

        size_t msg_pos = raw_text.find(kMsgTag, pos);
        if (msg_pos == std::string_view::npos) {
            std::string_view rem = raw_text.substr(pos);
            const bool maybe_hdr = rem.empty() || rem[0] == '<' ||
                                   rem.starts_with("to") || rem.starts_with(" to") ||
                                   std::string_view("<|start|>assistant").starts_with(rem) ||
                                   std::string_view("to=self<|message|>").starts_with(rem) ||
                                   std::string_view("to=user<|message|>").starts_with(rem) ||
                                   std::string_view("to=commentary<|message|>").starts_with(rem);
            if (!parsed_any && !maybe_hdr) {
                res.content = std::string(raw_text);
            }
            break;
        }

        std::string_view header = raw_text.substr(pos, msg_pos - pos);
        std::string recipient = "user";
        size_t to_pos = header.find("to=");
        if (to_pos != std::string_view::npos) {
            std::string_view r = header.substr(to_pos + 3);
            while (!r.empty() && (r.back() == ' ' || r.back() == '\t')) r.remove_suffix(1);
            recipient = std::string(r);
        } else if (!parsed_any) {
            // Unexpected format without "to="
            res.content = std::string(raw_text);
            break;
        }

        parsed_any = true;
        size_t body_start = msg_pos + kMsgTag.size();
        size_t p_eom = raw_text.find(kEom, body_start);
        size_t p_eot = raw_text.find(kEot, body_start);
        size_t p_end = raw_text.find(kEndOfText, body_start);
        size_t p_nxt = raw_text.find(kStartAsst, body_start);
        size_t body_end = std::min({p_eom, p_eot, p_end, p_nxt});
        std::string_view body = (body_end == std::string_view::npos)
            ? raw_text.substr(body_start)
            : raw_text.substr(body_start, body_end - body_start);

        auto append_clean_streaming = [&](std::string& dst, std::string_view sv) {
            if (body_end == std::string_view::npos) {
                size_t lt = sv.rfind('<');
                if (lt != std::string_view::npos) {
                    std::string_view tail = sv.substr(lt);
                    if (tail == "<" || tail.starts_with("<|") || tail.starts_with("<atem") ||
                        std::string_view("<atem:function_calls>").starts_with(tail) ||
                        std::string_view("<|eom|>").starts_with(tail) ||
                        std::string_view("<|eot|>").starts_with(tail) ||
                        std::string_view("<|end_of_text|>").starts_with(tail) ||
                        std::string_view("<|start|>").starts_with(tail)) {
                        sv = sv.substr(0, lt);
                    }
                }
            }
            dst.append(sv);
        };

        if (recipient == "self") {
            if (!res.reasoning_content.empty()) res.reasoning_content += "\n";
            append_clean_streaming(res.reasoning_content, body);
        } else {
            const bool is_tool_recipient = (recipient != "user" && recipient != "commentary");
            size_t atem_pos = is_tool_recipient
                ? std::min(body.find("<atem:"), body.find("<parameter"))
                : body.find("<atem:");
            if (atem_pos != std::string_view::npos) {
                append_clean_streaming(res.content, body.substr(0, atem_pos));
                parse_atem_calls(body.substr(atem_pos), res.tool_calls,
                                 is_tool_recipient ? std::string_view(recipient) : std::string_view(""));
            } else if (is_tool_recipient) {
                std::string_view trimmed = body;
                while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\n' || trimmed.front() == '\r' || trimmed.front() == '\t')) {
                    trimmed.remove_prefix(1);
                }
                while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\n' || trimmed.back() == '\r' || trimmed.back() == '\t')) {
                    trimmed.remove_suffix(1);
                }
                bool parsed_json = false;
                if (!trimmed.empty() && trimmed.front() == '{' && body_end != std::string_view::npos) {
                    try {
                        auto j = nlohmann::json::parse(trimmed);
                        if (j.is_object()) {
                            static std::atomic<uint64_t> g_json_call_seq{0};
                            uint64_t seq = ++g_json_call_seq;
                            res.tool_calls.push_back({
                                {"id", "call_muse_j" + std::to_string(seq)},
                                {"type", "function"},
                                {"function", {{"name", recipient}, {"arguments", j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)}}}
                            });
                            parsed_json = true;
                        }
                    } catch (...) {}
                }
                if (!parsed_json) {
                    append_clean_streaming(res.content, body);
                }
            } else {
                append_clean_streaming(res.content, body);
            }
        }

        if (body_end == std::string_view::npos) break;
        if (body_end == p_eom) pos = body_end + kEom.size();
        else if (body_end == p_eot) pos = body_end + kEot.size();
        else if (body_end == p_end) pos = body_end + kEndOfText.size();
        else pos = body_end;
    }

    return res;
}

namespace {

constexpr std::string_view kStreamStartAsst = "<|start|>assistant";
constexpr std::string_view kStreamMsgTag    = "<|message|>";
constexpr std::string_view kStreamEom       = "<|eom|>";
constexpr std::string_view kStreamEot       = "<|eot|>";
constexpr std::string_view kStreamEndOfText = "<|end_of_text|>";

// Splits `in` into valid UTF-8 written to `out_valid`, returning how many input bytes were consumed.
// When `flush == false`, an incomplete trailing multi-byte sequence (1..3 bytes) is left unconsumed
// so it can reassemble cleanly when the next token arrives. Truly invalid bytes (or truncated trailing
// bytes when `flush == true`) are replaced with U+FFFD (\xEF\xBF\xBD) matching nlohmann::json::replace.
void utf8_stream_split(std::string_view in, bool flush, std::string& out_valid, size_t& consumed) {
    out_valid.clear();
    out_valid.reserve(in.size());
    size_t i = 0;
    const size_t n = in.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c < 0x80) {
            out_valid.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        if ((c & 0xE0) == 0xC0) {
            if (c < 0xC2) {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }
            if (i + 2 > n) {
                if (!flush) { consumed = i; return; }
                out_valid.append("\xEF\xBF\xBD", 3);
                consumed = n;
                return;
            }
            const unsigned char b1 = static_cast<unsigned char>(in[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                out_valid.append(in.data() + i, 2);
                i += 2;
            } else {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        if ((c & 0xF0) == 0xE0) {
            if (i + 1 < n) {
                const unsigned char b1 = static_cast<unsigned char>(in[i + 1]);
                const bool b1_ok = ((b1 & 0xC0) == 0x80) &&
                                   !(c == 0xE0 && b1 < 0xA0) &&
                                   !(c == 0xED && b1 >= 0xA0);
                if (!b1_ok) {
                    out_valid.append("\xEF\xBF\xBD", 3);
                    ++i;
                    continue;
                }
            }
            if (i + 3 > n) {
                if (!flush) { consumed = i; return; }
                out_valid.append("\xEF\xBF\xBD", 3);
                consumed = n;
                return;
            }
            const unsigned char b2 = static_cast<unsigned char>(in[i + 2]);
            if ((b2 & 0xC0) == 0x80) {
                out_valid.append(in.data() + i, 3);
                i += 3;
            } else {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        if ((c & 0xF8) == 0xF0 && c <= 0xF4) {
            if (i + 1 < n) {
                const unsigned char b1 = static_cast<unsigned char>(in[i + 1]);
                const bool b1_ok = ((b1 & 0xC0) == 0x80) &&
                                   !(c == 0xF0 && b1 < 0x90) &&
                                   !(c == 0xF4 && b1 >= 0x90);
                if (!b1_ok) {
                    out_valid.append("\xEF\xBF\xBD", 3);
                    ++i;
                    continue;
                }
            }
            if (i + 2 < n) {
                const unsigned char b2 = static_cast<unsigned char>(in[i + 2]);
                if ((b2 & 0xC0) != 0x80) {
                    out_valid.append("\xEF\xBF\xBD", 3);
                    ++i;
                    continue;
                }
            }
            if (i + 4 > n) {
                if (!flush) { consumed = i; return; }
                out_valid.append("\xEF\xBF\xBD", 3);
                consumed = n;
                return;
            }
            const unsigned char b3 = static_cast<unsigned char>(in[i + 3]);
            if ((b3 & 0xC0) == 0x80) {
                out_valid.append(in.data() + i, 4);
                i += 4;
            } else {
                out_valid.append("\xEF\xBF\xBD", 3);
                ++i;
            }
            continue;
        }
        out_valid.append("\xEF\xBF\xBD", 3);
        ++i;
    }
    consumed = n;
}

std::string json_escape_valid_utf8(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : sv) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xF]);
                    out.push_back(kHex[c & 0xF]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string json_quote_str(std::string_view sv) {
    std::string clean;
    size_t consumed = 0;
    utf8_stream_split(sv, true, clean, consumed);
    std::string out;
    out.reserve(clean.size() + 2);
    out.push_back('"');
    out += json_escape_valid_utf8(clean);
    out.push_back('"');
    return out;
}

std::string format_typed_param_value(std::string_view val_str) {
    if (val_str == "true") return "true";
    if (val_str == "false") return "false";
    if (val_str == "null") return "null";
    if (!val_str.empty() && (val_str.front() == '{' || val_str.front() == '[')) {
        try {
            auto j = nlohmann::json::parse(val_str);
            return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        } catch (...) {
            // Fall through to JSON string serialization
        }
    }
    return json_quote_str(val_str);
}

bool could_be_scalar_literal(std::string_view sv) {
    if (sv.empty() || sv.size() > 5) return false;
    return std::string_view("true").starts_with(sv) ||
           std::string_view("false").starts_with(sv) ||
           std::string_view("null").starts_with(sv);
}

size_t holdback_for_tags(std::string_view sv, std::initializer_list<std::string_view> tags) {
    size_t hold = 0;
    for (std::string_view tag : tags) {
        if (tag.size() <= 1) continue;
        const size_t max_k = std::min(sv.size(), tag.size() - 1);
        for (size_t k = max_k; k > hold; --k) {
            if (sv.substr(sv.size() - k) == tag.substr(0, k)) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

struct TermMatch {
    size_t pos = std::string_view::npos;
    size_t consume = 0;
};

TermMatch find_msg_terminator(std::string_view sv) {
    const size_t p_eom = sv.find(kStreamEom);
    const size_t p_eot = sv.find(kStreamEot);
    const size_t p_end = sv.find(kStreamEndOfText);
    const size_t p_nxt = sv.find(kStreamStartAsst);
    const size_t best = std::min({p_eom, p_eot, p_end, p_nxt});
    if (best == std::string_view::npos) return {};
    if (best == p_eom) return {best, kStreamEom.size()};
    if (best == p_eot) return {best, kStreamEot.size()};
    if (best == p_end) return {best, kStreamEndOfText.size()};
    return {best, 0}; // leave <|start|>assistant for ExpectHeader
}

TermMatch find_param_end(std::string_view sv, bool is_atem) {
    const std::string_view close_tag = is_atem
        ? std::string_view("</atem:parameter>")
        : std::string_view("</parameter>");
    const size_t p_close = sv.find(close_tag);
    const size_t p_inv   = sv.find("</atem:invoke>");
    const size_t p_fc    = sv.find("</atem:function_calls>");
    const auto   tm      = find_msg_terminator(sv);
    const size_t best    = std::min({p_close, p_inv, p_fc, tm.pos});
    if (best == std::string_view::npos) return {};
    if (best == p_close) return {best, close_tag.size()};
    // Emergency boundary: leave the outer closing tag / message terminator for InAtemBody
    return {best, 0};
}

std::string_view strip_trailing_partial_tag(std::string_view sv) {
    const size_t lt = sv.rfind('<');
    if (lt == std::string_view::npos) return sv;
    const std::string_view tail = sv.substr(lt);
    if (tail == "<" || tail.starts_with("<|") || tail.starts_with("<atem") ||
        std::string_view("<atem:function_calls>").starts_with(tail) ||
        std::string_view("<parameter").starts_with(tail) ||
        std::string_view("<|eom|>").starts_with(tail) ||
        std::string_view("<|eot|>").starts_with(tail) ||
        std::string_view("<|end_of_text|>").starts_with(tail) ||
        std::string_view("<|start|>assistant").starts_with(tail)) {
        return sv.substr(0, lt);
    }
    return sv;
}

std::string next_stream_call_id() {
    static std::atomic<uint64_t> g_stream_call_seq{0};
    return "call_muse_" + std::to_string(++g_stream_call_seq);
}

} // namespace

MuseGlimmerStreamParser::MuseGlimmerStreamParser(MuseGlimmerStreamCallbacks cb)
    : cb_(std::move(cb)) {}

void MuseGlimmerStreamParser::feed(std::string_view chunk) {
    if (chunk.empty()) return;
    buf_.append(chunk);
    process_(false);
}

void MuseGlimmerStreamParser::finish() {
    process_(true);
}

void MuseGlimmerStreamParser::emit_reasoning_(std::string_view sv, bool flush_utf8) {
    if (!sv.empty()) reasoning_utf8_pending_.append(sv);
    if (reasoning_utf8_pending_.empty()) return;
    std::string valid;
    size_t consumed = 0;
    utf8_stream_split(reasoning_utf8_pending_, flush_utf8, valid, consumed);
    reasoning_utf8_pending_.erase(0, consumed);
    if (!valid.empty()) {
        if (need_reasoning_newline_) {
            need_reasoning_newline_ = false;
            if (cb_.on_reasoning) cb_.on_reasoning("\n");
        }
        emitted_any_reasoning_ = true;
        if (cb_.on_reasoning) cb_.on_reasoning(valid);
    }
}

void MuseGlimmerStreamParser::emit_content_(std::string_view sv, bool flush_utf8) {
    if (!sv.empty()) content_utf8_pending_.append(sv);
    if (content_utf8_pending_.empty()) return;
    std::string valid;
    size_t consumed = 0;
    utf8_stream_split(content_utf8_pending_, flush_utf8, valid, consumed);
    content_utf8_pending_.erase(0, consumed);
    if (!valid.empty() && cb_.on_content) {
        cb_.on_content(valid);
    }
}

void MuseGlimmerStreamParser::begin_tool_call_(const std::string& fn_name) {
    if (tool_open_) finish_tool_call_();
    cur_tool_idx_ = tool_count_++;
    cur_tool_params_ = 0;
    tool_open_ = true;
    const std::string id = next_stream_call_id();
    if (cb_.on_tool_call_start) {
        cb_.on_tool_call_start(cur_tool_idx_, id, fn_name);
    }
    if (cb_.on_tool_call_args) {
        cb_.on_tool_call_args(cur_tool_idx_, "{");
    }
}

void MuseGlimmerStreamParser::finish_tool_call_() {
    if (!tool_open_) return;
    if (cb_.on_tool_call_args) {
        cb_.on_tool_call_args(cur_tool_idx_, "}");
    }
    if (cb_.on_tool_call_end) {
        cb_.on_tool_call_end(cur_tool_idx_);
    }
    tool_open_ = false;
    cur_tool_params_ = 0;
}

void MuseGlimmerStreamParser::emit_complete_param_(const std::string& name, std::string_view val) {
    if (!tool_open_ || name.empty()) return;
    std::string frag;
    if (cur_tool_params_ > 0) frag.push_back(',');
    frag += json_quote_str(name);
    frag.push_back(':');
    frag += format_typed_param_value(val);
    ++cur_tool_params_;
    if (cb_.on_tool_call_args) {
        cb_.on_tool_call_args(cur_tool_idx_, frag);
    }
}

void MuseGlimmerStreamParser::flush_param_string_utf8_(bool flush_utf8) {
    if (param_utf8_pending_.empty()) return;
    std::string valid;
    size_t consumed = 0;
    utf8_stream_split(param_utf8_pending_, flush_utf8, valid, consumed);
    param_utf8_pending_.erase(0, consumed);
    if (param_string_opened_ && !valid.empty() && cb_.on_tool_call_args) {
        const std::string escaped = json_escape_valid_utf8(valid);
        if (!escaped.empty()) {
            cb_.on_tool_call_args(cur_tool_idx_, escaped);
        }
    }
}

void MuseGlimmerStreamParser::process_(bool flush) {
    while (true) {
        if (state_ == State::ExpectHeader) {
            size_t ws = 0;
            while (ws < buf_.size() && (buf_[ws] == ' ' || buf_[ws] == '\n' || buf_[ws] == '\r')) ++ws;
            if (ws > 0) buf_.erase(0, ws);
            if (buf_.empty()) break;

            if (std::string_view(buf_).starts_with(kStreamStartAsst)) {
                buf_.erase(0, kStreamStartAsst.size());
                size_t sp = 0;
                while (sp < buf_.size() && buf_[sp] == ' ') ++sp;
                if (sp > 0) buf_.erase(0, sp);
                if (buf_.empty()) break;
            }

            const size_t msg_pos = buf_.find(kStreamMsgTag);
            if (msg_pos == std::string::npos) {
                const std::string_view rem(buf_);
                const bool maybe_hdr =
                    rem[0] == '<' ||
                    rem.starts_with("to") ||
                    std::string_view("to=").starts_with(rem) ||
                    kStreamStartAsst.starts_with(rem);
                const bool hdr_too_long = (rem.size() > 160 || rem.find('\n') != std::string_view::npos);
                if (!maybe_hdr || hdr_too_long) {
                    state_ = State::InPlainFallback;
                    continue;
                }
                if (flush) {
                    if (!maybe_hdr) {
                        emit_content_(rem, true);
                    }
                    buf_.clear();
                }
                break;
            }

            const std::string_view header(buf_.data(), msg_pos);
            const size_t to_pos = header.find("to=");
            if (to_pos == std::string_view::npos) {
                if (!parsed_any_) {
                    state_ = State::InPlainFallback;
                    continue;
                }
                cur_recipient_ = "user";
            } else {
                std::string_view r = header.substr(to_pos + 3);
                while (!r.empty() && (r.back() == ' ' || r.back() == '\t')) r.remove_suffix(1);
                cur_recipient_ = std::string(r);
            }

            buf_.erase(0, msg_pos + kStreamMsgTag.size());
            parsed_any_ = true;
            if (cur_recipient_ == "self") {
                if (emitted_any_reasoning_) need_reasoning_newline_ = true;
                in_tool_recipient_ = false;
                state_ = State::InReasoning;
            } else if (cur_recipient_ == "user" || cur_recipient_ == "commentary") {
                in_tool_recipient_ = false;
                state_ = State::InContent;
            } else {
                in_tool_recipient_ = true;
                state_ = State::InToolBody;
            }
            continue;
        }

        if (state_ == State::InPlainFallback) {
            if (!buf_.empty()) {
                emit_content_(buf_, flush);
                buf_.clear();
            } else if (flush) {
                emit_content_({}, true);
            }
            break;
        }

        if (state_ == State::InReasoning) {
            const auto tm = find_msg_terminator(buf_);
            if (tm.pos != std::string_view::npos) {
                emit_reasoning_(std::string_view(buf_.data(), tm.pos), true);
                buf_.erase(0, tm.pos + tm.consume);
                state_ = State::ExpectHeader;
                continue;
            }
            if (flush) {
                emit_reasoning_(strip_trailing_partial_tag(buf_), true);
                buf_.clear();
                break;
            }
            const size_t hold = holdback_for_tags(
                buf_, {kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst, "<atem:function_calls>"});
            const size_t safe = buf_.size() - hold;
            if (safe > 0) {
                emit_reasoning_(std::string_view(buf_.data(), safe), false);
                buf_.erase(0, safe);
            }
            break;
        }

        if (state_ == State::InContent) {
            const auto tm = find_msg_terminator(buf_);
            const size_t p_atem = in_tool_recipient_
                ? std::min(buf_.find("<atem:"), buf_.find("<parameter"))
                : buf_.find("<atem:");
            if (p_atem != std::string::npos && (tm.pos == std::string_view::npos || p_atem < tm.pos)) {
                emit_content_(std::string_view(buf_.data(), p_atem), true);
                buf_.erase(0, p_atem);
                state_ = State::InAtemBody;
                continue;
            }
            if (tm.pos != std::string_view::npos) {
                emit_content_(std::string_view(buf_.data(), tm.pos), true);
                buf_.erase(0, tm.pos + tm.consume);
                state_ = State::ExpectHeader;
                continue;
            }
            if (flush) {
                emit_content_(strip_trailing_partial_tag(buf_), true);
                buf_.clear();
                break;
            }
            const size_t hold = in_tool_recipient_
                ? holdback_for_tags(buf_, {kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst, "<atem:", "<parameter"})
                : holdback_for_tags(buf_, {kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst, "<atem:"});
            const size_t safe = buf_.size() - hold;
            if (safe > 0) {
                emit_content_(std::string_view(buf_.data(), safe), false);
                buf_.erase(0, safe);
            }
            break;
        }

        if (state_ == State::InToolBody) {
            const auto tm = find_msg_terminator(buf_);
            const size_t limit = (tm.pos != std::string_view::npos) ? tm.pos : buf_.size();
            size_t nonws = 0;
            while (nonws < limit &&
                   (buf_[nonws] == ' ' || buf_[nonws] == '\n' || buf_[nonws] == '\r' || buf_[nonws] == '\t')) {
                ++nonws;
            }
            if (nonws == limit) {
                if (tm.pos != std::string_view::npos) {
                    buf_.erase(0, tm.pos + tm.consume);
                    state_ = State::ExpectHeader;
                    continue;
                }
                if (flush) {
                    buf_.clear();
                }
                break;
            }
            const std::string_view rest(buf_.data() + nonws, limit - nonws);
            if (rest.starts_with("<atem:") || rest.starts_with("<parameter")) {
                buf_.erase(0, nonws);
                state_ = State::InAtemBody;
                continue;
            }
            if (tm.pos == std::string_view::npos && !flush &&
                (std::string_view("<atem:").starts_with(rest) ||
                 std::string_view("<parameter").starts_with(rest))) {
                break;
            }
            if (rest.front() == '{') {
                buf_.erase(0, nonws);
                state_ = State::InToolJson;
                continue;
            }
            // Fallback: non-tool text under a tool recipient (still watches for <atem: later)
            state_ = State::InContent;
            continue;
        }

        if (state_ == State::InToolJson) {
            const auto tm = find_msg_terminator(buf_);
            if (tm.pos == std::string_view::npos && !flush) {
                break;
            }
            const size_t end_pos = (tm.pos != std::string_view::npos) ? tm.pos : buf_.size();
            std::string_view body(buf_.data(), end_pos);
            std::string_view trimmed = body;
            while (!trimmed.empty() &&
                   (trimmed.front() == ' ' || trimmed.front() == '\n' || trimmed.front() == '\r' || trimmed.front() == '\t')) {
                trimmed.remove_prefix(1);
            }
            while (!trimmed.empty() &&
                   (trimmed.back() == ' ' || trimmed.back() == '\n' || trimmed.back() == '\r' || trimmed.back() == '\t')) {
                trimmed.remove_suffix(1);
            }
            bool parsed_json = false;
            if (!trimmed.empty() && trimmed.front() == '{') {
                try {
                    auto j = nlohmann::json::parse(trimmed);
                    if (j.is_object()) {
                        cur_tool_idx_ = tool_count_++;
                        const std::string id = next_stream_call_id();
                        if (cb_.on_tool_call_start) cb_.on_tool_call_start(cur_tool_idx_, id, cur_recipient_);
                        const std::string dumped = j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
                        if (cb_.on_tool_call_args) cb_.on_tool_call_args(cur_tool_idx_, dumped);
                        if (cb_.on_tool_call_end) cb_.on_tool_call_end(cur_tool_idx_);
                        parsed_json = true;
                    }
                } catch (...) {}
            }
            if (!parsed_json && !body.empty()) {
                emit_content_(body, true);
            }
            if (tm.pos != std::string_view::npos) {
                buf_.erase(0, tm.pos + tm.consume);
                state_ = State::ExpectHeader;
                continue;
            }
            buf_.clear();
            break;
        }

        if (state_ == State::InAtemBody) {
            const size_t lt = buf_.find('<');
            if (lt == std::string::npos) {
                buf_.clear();
                if (flush) finish_tool_call_();
                break;
            }
            if (lt > 0) buf_.erase(0, lt);

            const std::string_view sv(buf_);
            if (sv.starts_with(kStreamEom)) {
                finish_tool_call_();
                buf_.erase(0, kStreamEom.size());
                state_ = State::ExpectHeader;
                continue;
            }
            if (sv.starts_with(kStreamEot)) {
                finish_tool_call_();
                buf_.erase(0, kStreamEot.size());
                state_ = State::ExpectHeader;
                continue;
            }
            if (sv.starts_with(kStreamEndOfText)) {
                finish_tool_call_();
                buf_.erase(0, kStreamEndOfText.size());
                state_ = State::ExpectHeader;
                continue;
            }
            if (sv.starts_with(kStreamStartAsst)) {
                finish_tool_call_();
                state_ = State::ExpectHeader;
                continue;
            }
            if (sv.starts_with("<atem:function_calls>")) {
                buf_.erase(0, std::string_view("<atem:function_calls>").size());
                continue;
            }
            if (sv.starts_with("</atem:invoke>")) {
                finish_tool_call_();
                buf_.erase(0, std::string_view("</atem:invoke>").size());
                continue;
            }
            if (sv.starts_with("</atem:function_calls>")) {
                finish_tool_call_();
                buf_.erase(0, std::string_view("</atem:function_calls>").size());
                continue;
            }
            if (sv.starts_with("<atem:invoke")) {
                const size_t gt = sv.find('>');
                if (gt == std::string_view::npos) {
                    if (flush) { finish_tool_call_(); buf_.clear(); }
                    break;
                }
                const std::string_view tag = sv.substr(0, gt);
                std::string fn_name = extract_xml_attr(tag, "name");
                if (fn_name.empty() && in_tool_recipient_) fn_name = cur_recipient_;
                buf_.erase(0, gt + 1);
                if (!fn_name.empty()) {
                    begin_tool_call_(fn_name);
                }
                continue;
            }
            const bool is_atem_p = sv.starts_with("<atem:parameter");
            const bool is_plain_p = !is_atem_p && sv.starts_with("<parameter");
            if (is_atem_p || is_plain_p) {
                const size_t kw_len = is_atem_p ? 15 : 10;
                if (sv.size() == kw_len) {
                    if (flush) { finish_tool_call_(); buf_.clear(); }
                    break;
                }
                const char next_c = sv[kw_len];
                if (next_c == ' ' || next_c == '\t' || next_c == '\n' || next_c == '\r' || next_c == '>' || next_c == '/') {
                    const size_t gt = sv.find('>');
                    if (gt == std::string_view::npos) {
                        if (flush) { finish_tool_call_(); buf_.clear(); }
                        break;
                    }
                    const std::string_view tag = sv.substr(0, gt);
                    const bool self_closing = (!tag.empty() && tag.back() == '/');
                    const std::string pname = extract_xml_attr(tag, "name");
                    if (!tool_open_ && in_tool_recipient_ && !cur_recipient_.empty()) {
                        begin_tool_call_(cur_recipient_);
                    }
                    if (self_closing) {
                        const std::string val = extract_xml_attr(tag, "value");
                        buf_.erase(0, gt + 1);
                        emit_complete_param_(pname, val);
                        continue;
                    }
                    buf_.erase(0, gt + 1);
                    cur_param_name_ = pname;
                    cur_param_is_atem_ = is_atem_p;
                    cur_param_buf_.clear();
                    param_utf8_pending_.clear();
                    param_string_opened_ = false;
                    state_ = State::InParamDecide;
                    continue;
                }
            }

            // Check if `sv` is a partial prefix of any recognized tag in InAtemBody
            static constexpr std::string_view kAtemTags[] = {
                kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst,
                "<atem:function_calls>", "</atem:function_calls>",
                "<atem:invoke", "</atem:invoke>",
                "<atem:parameter", "<parameter"
            };
            bool is_prefix = false;
            for (std::string_view t : kAtemTags) {
                if (t.starts_with(sv)) { is_prefix = true; break; }
            }
            if (is_prefix && !flush) {
                break;
            }
            if (flush) {
                finish_tool_call_();
                buf_.clear();
                break;
            }
            // Unrecognized '<...' inside <atem:function_calls>: skip '<' and continue scanning
            buf_.erase(0, 1);
            continue;
        }

        if (state_ == State::InParamDecide) {
            const auto pm = find_param_end(buf_, cur_param_is_atem_);
            if (pm.pos != std::string_view::npos || flush) {
                const size_t end_pos = (pm.pos != std::string_view::npos) ? pm.pos : buf_.size();
                cur_param_buf_.append(buf_.data(), end_pos);
                buf_.erase(0, end_pos + pm.consume);
                emit_complete_param_(cur_param_name_, cur_param_buf_);
                cur_param_buf_.clear();
                state_ = State::InAtemBody;
                if (flush && pm.pos == std::string_view::npos) {
                    finish_tool_call_();
                    buf_.clear();
                    break;
                }
                continue;
            }
            const std::string_view close_tag = cur_param_is_atem_
                ? std::string_view("</atem:parameter>")
                : std::string_view("</parameter>");
            const size_t hold = holdback_for_tags(
                buf_, {close_tag, "</atem:invoke>", "</atem:function_calls>",
                       kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst});
            const size_t safe = buf_.size() - hold;
            if (safe > 0) {
                cur_param_buf_.append(buf_.data(), safe);
                buf_.erase(0, safe);
            }
            if (cur_param_buf_.empty()) break;

            if (cur_param_buf_.front() == '{' || cur_param_buf_.front() == '[') {
                state_ = State::InParamJson;
                continue;
            }
            if (could_be_scalar_literal(cur_param_buf_)) {
                break;
            }
            // Guaranteed JSON string parameter -> stream live!
            state_ = State::InParamString;
            if (tool_open_ && !cur_param_name_.empty()) {
                std::string hdr;
                if (cur_tool_params_ > 0) hdr.push_back(',');
                hdr += json_quote_str(cur_param_name_);
                hdr += ":\"";
                ++cur_tool_params_;
                param_string_opened_ = true;
                if (cb_.on_tool_call_args) cb_.on_tool_call_args(cur_tool_idx_, hdr);
            } else {
                param_string_opened_ = false;
            }
            param_utf8_pending_ = std::move(cur_param_buf_);
            cur_param_buf_.clear();
            flush_param_string_utf8_(false);
            continue;
        }

        if (state_ == State::InParamString) {
            const auto pm = find_param_end(buf_, cur_param_is_atem_);
            if (pm.pos != std::string_view::npos || flush) {
                const size_t end_pos = (pm.pos != std::string_view::npos) ? pm.pos : buf_.size();
                if (end_pos > 0) {
                    param_utf8_pending_.append(buf_.data(), end_pos);
                }
                buf_.erase(0, end_pos + pm.consume);
                flush_param_string_utf8_(true);
                if (param_string_opened_ && cb_.on_tool_call_args) {
                    cb_.on_tool_call_args(cur_tool_idx_, "\"");
                }
                param_string_opened_ = false;
                param_utf8_pending_.clear();
                state_ = State::InAtemBody;
                if (flush && pm.pos == std::string_view::npos) {
                    finish_tool_call_();
                    buf_.clear();
                    break;
                }
                continue;
            }
            const std::string_view close_tag = cur_param_is_atem_
                ? std::string_view("</atem:parameter>")
                : std::string_view("</parameter>");
            const size_t hold = holdback_for_tags(
                buf_, {close_tag, "</atem:invoke>", "</atem:function_calls>",
                       kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst});
            const size_t safe = buf_.size() - hold;
            if (safe > 0) {
                param_utf8_pending_.append(buf_.data(), safe);
                buf_.erase(0, safe);
                flush_param_string_utf8_(false);
            }
            break;
        }

        if (state_ == State::InParamJson) {
            const auto pm = find_param_end(buf_, cur_param_is_atem_);
            if (pm.pos != std::string_view::npos || flush) {
                const size_t end_pos = (pm.pos != std::string_view::npos) ? pm.pos : buf_.size();
                if (end_pos > 0) cur_param_buf_.append(buf_.data(), end_pos);
                buf_.erase(0, end_pos + pm.consume);
                emit_complete_param_(cur_param_name_, cur_param_buf_);
                cur_param_buf_.clear();
                state_ = State::InAtemBody;
                if (flush && pm.pos == std::string_view::npos) {
                    finish_tool_call_();
                    buf_.clear();
                    break;
                }
                continue;
            }
            const std::string_view close_tag = cur_param_is_atem_
                ? std::string_view("</atem:parameter>")
                : std::string_view("</parameter>");
            const size_t hold = holdback_for_tags(
                buf_, {close_tag, "</atem:invoke>", "</atem:function_calls>",
                       kStreamEom, kStreamEot, kStreamEndOfText, kStreamStartAsst});
            const size_t safe = buf_.size() - hold;
            if (safe > 0) {
                cur_param_buf_.append(buf_.data(), safe);
                buf_.erase(0, safe);
            }
            break;
        }
    }
}

MuseGlimmerTokenizer::~MuseGlimmerTokenizer() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
}

void MuseGlimmerTokenizer::compile_regex_() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }

    // inkling2 / o200k_base pre-tokenizer regex
    static constexpr const char* kPat =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        "|\\p{N}{1,3}"
        "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
        "|\\s*[\\r\\n]+"
        "|\\s+(?!\\S)"
        "|\\s+";
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    regex_ = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(kPat), PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
    if (!regex_) {
        throw std::runtime_error("MuseGlimmerTokenizer: PCRE2 compile failed");
    }
    pcre2_jit_compile(regex_, PCRE2_JIT_COMPLETE);
}

void MuseGlimmerTokenizer::load_from_gguf(const GgufLoader& gguf) {
    compile_regex_();

    auto tokens = gguf.read_string_array("tokenizer.ggml.tokens");
    if (tokens.empty()) {
        throw std::runtime_error("MuseGlimmerTokenizer: GGUF missing tokenizer.ggml.tokens");
    }
    auto ttypes = gguf.read_i32_array("tokenizer.ggml.token_type");
    auto merges = gguf.read_string_array("tokenizer.ggml.merges");

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    build_byte_level_tables(byte_to_utf8, utf8_to_byte);

    const size_t n_vocab = tokens.size();
    id_to_piece_.assign(n_vocab, "");
    is_special_.assign(n_vocab, false);
    piece_to_id_.clear();
    piece_to_id_.reserve(n_vocab * 2);
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2 + 16);
    specials_.clear();

    for (size_t id = 0; id < n_vocab; ++id) {
        const int tt = (id < ttypes.size()) ? ttypes[id] : 1;
        const bool special = (tt == 3 || tt == 4);
        if (special) {
            id_to_piece_[id] = tokens[id];
            is_special_[id] = true;
            piece_to_id_[tokens[id]] = static_cast<int64_t>(id);
            specials_.emplace_back(tokens[id], static_cast<int64_t>(id));
        } else {
            std::string raw = decode_byte_level_piece(tokens[id], utf8_to_byte);
            id_to_piece_[id] = raw;
            piece_to_id_[raw] = static_cast<int64_t>(id);
        }
    }

    int32_t rank = 0;
    for (const auto& m : merges) {
        const size_t sp = m.find(' ');
        if (sp == std::string::npos) {
            ++rank;
            continue;
        }
        std::string a = decode_byte_level_piece(m.substr(0, sp), utf8_to_byte);
        std::string b = decode_byte_level_piece(m.substr(sp + 1), utf8_to_byte);
        std::string key;
        key.reserve(a.size() + 1 + b.size());
        key.append(a);
        key.push_back('\0');
        key.append(b);
        merge_ranks_[std::move(key)] = rank++;
    }

    bos_id_ = gguf.get_int("tokenizer.ggml.bos_token_id", 200000);
    eos_id_ = gguf.get_int("tokenizer.ggml.eos_token_id", 200001);
    eot_id_ = gguf.get_int("tokenizer.ggml.eot_token_id", 200008);

    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    std::fprintf(stderr, "[MuseGlimmerTokenizer] Loaded %zu vocab (%zu merges, %zu specials, bos=%lld eos=%lld eot=%lld)\n",
                 n_vocab, merges.size(), specials_.size(),
                 static_cast<long long>(bos_id_), static_cast<long long>(eos_id_), static_cast<long long>(eot_id_));
}

void MuseGlimmerTokenizer::load_from_hf_dir(const std::string& dir) {
    compile_regex_();

    std::ifstream tf(dir + "/tokenizer.json");
    if (!tf.is_open()) {
        throw std::runtime_error("MuseGlimmerTokenizer: failed to open " + dir + "/tokenizer.json");
    }
    nlohmann::json tj;
    tf >> tj;

    if (!tj.contains("model") || !tj["model"].is_object()) {
        throw std::runtime_error("MuseGlimmerTokenizer: tokenizer.json missing 'model' object");
    }
    const auto& model = tj["model"];
    const auto& vocab = model.at("vocab");
    const auto& merges = model.at("merges");

    int64_t max_id = -1;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const int64_t id = it.value().get<int64_t>();
        if (id > max_id) max_id = id;
    }
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& at : tj["added_tokens"]) {
            if (!at.is_object() || !at.contains("id")) continue;
            const int64_t id = at["id"].get<int64_t>();
            if (id > max_id) max_id = id;
        }
    }
    if (max_id < 0) {
        throw std::runtime_error("MuseGlimmerTokenizer: empty vocab in " + dir + "/tokenizer.json");
    }

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    build_byte_level_tables(byte_to_utf8, utf8_to_byte);

    const size_t n_vocab = static_cast<size_t>(max_id + 1);
    id_to_piece_.assign(n_vocab, "");
    is_special_.assign(n_vocab, false);
    piece_to_id_.clear();
    piece_to_id_.reserve(n_vocab * 2);
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2 + 16);
    specials_.clear();

    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const int64_t id = it.value().get<int64_t>();
        if (id < 0 || static_cast<size_t>(id) >= n_vocab) continue;
        std::string raw = decode_byte_level_piece(it.key(), utf8_to_byte);
        id_to_piece_[static_cast<size_t>(id)] = raw;
        piece_to_id_[raw] = id;
    }

    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& at : tj["added_tokens"]) {
            if (!at.is_object() || !at.contains("id") || !at.contains("content")) continue;
            const int64_t id = at["id"].get<int64_t>();
            if (id < 0 || static_cast<size_t>(id) >= n_vocab) continue;
            const std::string content = at["content"].get<std::string>();
            const bool special = at.value("special", true);
            id_to_piece_[static_cast<size_t>(id)] = content;
            is_special_[static_cast<size_t>(id)] = special;
            piece_to_id_[content] = id;
            specials_.emplace_back(content, id);
        }
    }

    int32_t rank = 0;
    for (const auto& m : merges) {
        std::string ma, mb;
        if (m.is_array() && m.size() >= 2) {
            ma = m[0].get<std::string>();
            mb = m[1].get<std::string>();
        } else if (m.is_string()) {
            const std::string ms = m.get<std::string>();
            const size_t sp = ms.find(' ');
            if (sp == std::string::npos) {
                ++rank;
                continue;
            }
            ma = ms.substr(0, sp);
            mb = ms.substr(sp + 1);
        } else {
            ++rank;
            continue;
        }
        std::string a = decode_byte_level_piece(ma, utf8_to_byte);
        std::string b = decode_byte_level_piece(mb, utf8_to_byte);
        std::string key;
        key.reserve(a.size() + 1 + b.size());
        key.append(a);
        key.push_back('\0');
        key.append(b);
        merge_ranks_[std::move(key)] = rank++;
    }

    bos_id_ = 200000;
    eos_id_ = 200001;
    eot_id_ = 200008;
    std::ifstream cf(dir + "/tokenizer_config.json");
    if (cf.is_open()) {
        try {
            nlohmann::json cj;
            cf >> cj;
            auto lookup_tok = [&](const char* field, int64_t& dst) {
                if (!cj.contains(field)) return;
                std::string tok;
                if (cj[field].is_string()) tok = cj[field].get<std::string>();
                else if (cj[field].is_object() && cj[field].contains("content")) tok = cj[field]["content"].get<std::string>();
                if (!tok.empty()) {
                    auto it = piece_to_id_.find(tok);
                    if (it != piece_to_id_.end()) dst = it->second;
                }
            };
            lookup_tok("bos_token", bos_id_);
            lookup_tok("eos_token", eos_id_);
        } catch (...) {
        }
    }
    if (auto it = piece_to_id_.find("<|eot|>"); it != piece_to_id_.end()) {
        eot_id_ = it->second;
    }

    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    std::fprintf(stderr, "[MuseGlimmerTokenizer] Loaded HF %zu vocab (%zu merges, %zu specials, bos=%lld eos=%lld eot=%lld)\n",
                 n_vocab, merges.size(), specials_.size(),
                 static_cast<long long>(bos_id_), static_cast<long long>(eos_id_), static_cast<long long>(eot_id_));
}

void MuseGlimmerTokenizer::bpe_encode_bytes(std::string_view bytes, std::vector<int64_t>& out) const {
    if (bytes.empty()) return;
    if (bytes.size() == 1) {
        auto it = piece_to_id_.find(std::string(bytes));
        if (it != piece_to_id_.end()) out.push_back(it->second);
        return;
    }

    std::vector<std::string> parts;
    parts.reserve(bytes.size());
    for (unsigned char c : bytes) {
        parts.emplace_back(1, static_cast<char>(c));
    }

    std::string key;
    while (parts.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = parts.size();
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
        parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto& p : parts) {
        auto it = piece_to_id_.find(p);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int64_t> MuseGlimmerTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int64_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 16);

    std::unordered_map<std::string_view, std::vector<int64_t>> chunk_cache;
    chunk_cache.reserve(1024);
    std::vector<int64_t> tmp_ids;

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

    auto encode_plain = [&](std::string_view plain) {
        if (plain.empty()) return;
        if (!regex_) {
            encode_chunk(plain);
            return;
        }
        pcre2_match_data* md = pcre2_match_data_create_from_pattern(regex_, nullptr);
        PCRE2_SIZE offset = 0;
        const PCRE2_SIZE len = plain.size();
        uint32_t match_opts = 0;
        while (offset < len) {
            int rc = pcre2_match(
                regex_, reinterpret_cast<PCRE2_SPTR>(plain.data()), len, offset,
                match_opts, md, nullptr);
            match_opts = PCRE2_NO_UTF_CHECK;
            if (rc <= 0) {
                encode_chunk(plain.substr(offset));
                break;
            }
            PCRE2_SIZE* ovec = pcre2_get_ovector_pointer(md);
            if (ovec[0] > offset) {
                encode_chunk(plain.substr(offset, ovec[0] - offset));
            }
            if (ovec[1] > ovec[0]) {
                encode_chunk(plain.substr(ovec[0], ovec[1] - ovec[0]));
            }
            offset = (ovec[1] > offset) ? ovec[1] : (offset + 1);
        }
        pcre2_match_data_free(md);
    };

    if (!allow_special || specials_.empty()) {
        encode_plain(text);
        return out;
    }

    bool seen_first[256] = {};
    std::string first_chars;
    for (const auto& sp : specials_) {
        if (!sp.first.empty()) {
            const unsigned char c = static_cast<unsigned char>(sp.first[0]);
            if (!seen_first[c]) {
                seen_first[c] = true;
                first_chars.push_back(static_cast<char>(c));
            }
        }
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        const size_t cand = (first_chars.size() == 1)
                                ? text.find(first_chars[0], pos)
                                : text.find_first_of(first_chars, pos);
        if (cand == std::string_view::npos) {
            encode_plain(text.substr(plain_start));
            break;
        }
        size_t matched_idx = specials_.size();
        for (size_t i = 0; i < specials_.size(); ++i) {
            const auto& sp = specials_[i].first;
            if (cand + sp.size() <= text.size() &&
                text[cand] == sp[0] &&
                text.compare(cand, sp.size(), sp) == 0) {
                matched_idx = i;
                break;
            }
        }
        if (matched_idx < specials_.size()) {
            if (cand > plain_start) {
                encode_plain(text.substr(plain_start, cand - plain_start));
            }
            out.push_back(specials_[matched_idx].second);
            pos = cand + specials_[matched_idx].first.size();
            plain_start = pos;
        } else {
            pos = cand + 1;
        }
    }
    return out;
}

std::string MuseGlimmerTokenizer::decode(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int64_t id : ids) {
        out += decode_one(id, skip_special_tokens);
    }
    return out;
}

std::string MuseGlimmerTokenizer::decode_one(int64_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return {};
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return {};
    return id_to_piece_[static_cast<size_t>(id)];
}

} // namespace muse_glimmer
} // namespace hf
