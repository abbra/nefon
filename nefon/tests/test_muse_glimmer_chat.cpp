#include "inkling2_config.hpp"
#include "muse_glimmer_chat.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

using namespace hf::muse_glimmer;

int main() {
    // 1. Basic prompt formatting + reasoning_effort mapping
    {
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "system"}, {"content", "Be concise."}},
            {{"role", "user"}, {"content", "Hello <|world|>"}}
        });
        const std::string p = format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "medium", true);
        assert(p.find("<|begin_of_text|>") == 0);
        assert(p.find("Reasoning strength: 32.") != std::string::npos);
        assert(p.find("Be concise.") != std::string::npos);
        assert(p.find("<|start|>user<|message|>Hello < |world|><|eot|>") != std::string::npos);
        assert(p.ends_with("<|start|>assistant"));
        assert(format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "none", true).find("Reasoning strength: 0.") != std::string::npos);
        assert(format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "NONE", true).find("Reasoning strength: 0.") != std::string::npos);
        assert(format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "off", true).find("Reasoning strength: 0.") != std::string::npos);
        assert(format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "low", true).find("Reasoning strength: 8.") != std::string::npos);
        assert(format_muse_glimmer_chat_prompt(msgs, nlohmann::json(), "xhigh", true).find("Reasoning strength: 512.") != std::string::npos);
    }

    // 2. Tool definitions + tool_calls + tool output formatting
    {
        nlohmann::json tools = nlohmann::json::array({{
            {"type", "function"},
            {"function", {
                {"name", "get_weather"},
                {"description", "Get weather"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {{"city", {{"type", "string"}}}}}
                }}
            }}
        }});
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "user"}, {"content", "Weather in Paris?"}},
            {{"role", "assistant"}, {"tool_calls", nlohmann::json::array({{
                {"id", "c1"},
                {"type", "function"},
                {"function", {{"name", "get_weather"}, {"arguments", "{\"city\":\"Paris\"}"}}}
            }})}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "Sunny, 22C"}}
        });
        const std::string p = format_muse_glimmer_chat_prompt(msgs, tools, "high", true);
        assert(p.find("Reasoning strength: 256.") != std::string::npos);
        assert(p.find("get_weather(\"Get weather\")") != std::string::npos);
        assert(p.find("<|start|>assistant to=get_weather<|message|><atem:function_calls>") != std::string::npos);
        assert(p.find("<atem:parameter name=\"city\">Paris</atem:parameter>") != std::string::npos);
        assert(p.find("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nSunny, 22C\n</tool_output><|eot|>") != std::string::npos);
    }

    // 3. Response parser: reasoning + user content + tool_calls
    {
        const std::string raw =
            " to=self<|message|>Let me check.<|eom|>"
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        const auto parsed = parse_muse_glimmer_response(raw);
        assert(parsed.reasoning_content == "Let me check.");
        assert(parsed.content.empty());
        assert(parsed.tool_calls.size() == 1);
        assert(parsed.tool_calls[0]["function"]["name"] == "get_weather");
        const auto args = nlohmann::json::parse(parsed.tool_calls[0]["function"]["arguments"].get<std::string>());
        assert(args["city"] == "Paris");
        assert(args["days"] == "3");
    }

    {
        const std::string raw =
            " to=self<|message|>Thinking...<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>";
        const auto parsed = parse_muse_glimmer_response(raw);
        assert(parsed.reasoning_content == "Thinking...");
        assert(parsed.content == "The answer is 42.");
        assert(parsed.tool_calls.empty());
    }

    // Streaming partial header & partial <atem:function_calls suppression
    {
        for (const std::string& partial : {" to", " to=", " to=self", "<|start|>assistant to=self"}) {
            const auto p = parse_muse_glimmer_response(partial);
            if (!p.content.empty()) {
                std::fprintf(stderr, "FAIL partial header leaked into content: '%s'\n", p.content.c_str());
                return 1;
            }
        }
        const auto p_xml = parse_muse_glimmer_response(" to=self<|message|>Checking<atem:function_calls");
        if (p_xml.reasoning_content != "Checking" || !p_xml.content.empty()) {
            std::fprintf(stderr, "FAIL partial <atem: leaked: reasoning='%s' content='%s'\n",
                         p_xml.reasoning_content.c_str(), p_xml.content.c_str());
            return 1;
        }
        const auto p_user = parse_muse_glimmer_response(" to=user<|message|>Hello<atem");
        if (p_user.content != "Hello") {
            std::fprintf(stderr, "FAIL partial <atem tail in user content: '%s'\n", p_user.content.c_str());
            return 1;
        }
    }

    // 4. Optional real model directory detection if present
    const std::string model_dir = "models/Muse-Glimmer-1.5-30B-GGUF";
    if (std::filesystem::exists(model_dir)) {
        const auto arch = hf::detect_model_arch(model_dir);
        assert(arch == hf::ModelArch::MuseGlimmer);
    }

    // 5. Optional EXL3 Safetensors model directory detection + HF tokenizer test
    const std::string exl3_dir = "models/Muse-Glimmer-1.5-30B-EXL3-4.0bpw";
    if (std::filesystem::exists(exl3_dir + "/config.json") &&
        std::filesystem::exists(exl3_dir + "/tokenizer.json")) {
        const auto arch = hf::detect_model_arch(exl3_dir);
        assert(arch == hf::ModelArch::MuseGlimmer);
        MuseGlimmerTokenizer tok;
        tok.load_from_hf_dir(exl3_dir);
        assert(tok.vocab_size() == 202048);
        assert(tok.bos_token_id() == 200000);
        assert(tok.eos_token_id() == 200001);
        assert(tok.eot_token_id() == 200008);
        const auto ids = tok.encode("<|begin_of_text|>Hello world!<|eot|>", true);
        assert(!ids.empty());
        assert(ids.front() == tok.bos_token_id());
        assert(ids.back() == tok.eot_token_id());
        const std::string decoded = tok.decode(ids, true);
        assert(decoded == "Hello world!");

        // Benchmark 1.7 MB (~400K tokens) encode speed (catches PCRE2 O(N^2) UTF-8 re-validation)
        std::string filler =
            "In modern sparse mixture-of-experts language models, hybrid recurrent layers "
            "such as gated delta networks combine with block-sparse attention layers to "
            "balance linear-time long-context compression with exact token retrieval. ";
        std::string big;
        big.reserve(1800000);
        for (int i = 0; i < 8000; ++i) big += filler;
        const auto t0 = std::chrono::steady_clock::now();
        const auto big_ids = tok.encode(big, true);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[test_muse_glimmer_chat] 1.7MB encode -> %zu tokens in %.1f ms\n", big_ids.size(), ms);
        assert(big_ids.size() > 250000);
    }

    // 6. Anthropic-style tool definition with input_schema (no OpenAI wrapper)
    {
        nlohmann::json msgs = nlohmann::json::array({
            {{"role", "user"}, {"content", "check"}}
        });
        nlohmann::json tools = nlohmann::json::array({
            {
                {"name", "read"},
                {"description", "Read a file"},
                {"input_schema", {
                    {"type", "object"},
                    {"properties", {{"path", {{"type", "string"}}}}}
                }}
            }
        });
        const std::string prompt = format_muse_glimmer_chat_prompt(msgs, tools, "medium", true);
        assert(prompt.find("read(\"Read a file\"): ") != std::string::npos);
        assert(prompt.find("\"path\"") != std::string::npos);
    }

    // 7. Incomplete UTF-8 bytes inside <atem:parameter> must not throw during json::dump
    {
        const std::string raw =
            " to=get_weather<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Helsinki \xF0\x9F</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";
        const auto parsed = parse_muse_glimmer_response(raw);
        assert(parsed.tool_calls.size() == 1);
        assert(parsed.tool_calls[0]["function"]["name"] == "get_weather");
    }

    // 8. Flexible XML attribute quoting/spacing, self-closing value=, <parameter>, and JSON fallback
    {
        const std::string raw =
            " to=write<|message|><atem:function_calls>\n"
            "<atem:invoke name='write'>\n"
            "<atem:parameter name='path'>index.html</atem:parameter>\n"
            "<atem:parameter name = \"content\"><h1>Hello</h1></atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=write<|message|><atem:function_calls>\n"
            "<atem:parameter name=\"path\" value=\"style.css\" />\n"
            "<parameter name=\"content\">body {}</parameter>\n"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=write<|message|>{\"path\":\"app.js\",\"content\":\"console.log(1)\"}<|eot|>";
        const auto parsed = parse_muse_glimmer_response(raw);
        assert(parsed.tool_calls.size() == 3);
        auto a0 = nlohmann::json::parse(parsed.tool_calls[0]["function"]["arguments"].get<std::string>());
        auto a1 = nlohmann::json::parse(parsed.tool_calls[1]["function"]["arguments"].get<std::string>());
        auto a2 = nlohmann::json::parse(parsed.tool_calls[2]["function"]["arguments"].get<std::string>());
        assert(parsed.tool_calls[0]["function"]["name"] == "write");
        assert(a0["path"] == "index.html");
        assert(a0["content"] == "<h1>Hello</h1>");
        assert(parsed.tool_calls[1]["function"]["name"] == "write");
        assert(a1["path"] == "style.css");
        assert(a1["content"] == "body {}");
        assert(parsed.tool_calls[2]["function"]["name"] == "write");
        assert(a2["path"] == "app.js");
        assert(a2["content"] == "console.log(1)");
    }

    // 9. Incremental MuseGlimmerStreamParser: live tool-call streaming (1-byte & multi-byte chunks)
    {
        auto check = [](bool cond, const char* expr, int line) {
            if (!cond) {
                std::fprintf(stderr, "[test_muse_glimmer_chat] FAIL line %d: %s\n", line, expr);
                std::exit(1);
            }
        };
#define MG_CHECK(x) check((x), #x, __LINE__)

        struct StreamedTool {
            std::string id;
            std::string name;
            std::string args;
            size_t delta_chunks = 0;
            bool ended = false;
        };
        auto run_stream = [&](std::string_view raw, size_t step, bool call_finish,
                              std::string& out_reasoning, std::string& out_content,
                              std::vector<StreamedTool>& out_tools) {
            out_reasoning.clear();
            out_content.clear();
            out_tools.clear();
            MuseGlimmerStreamCallbacks cbs;
            cbs.on_reasoning = [&](std::string_view sv) { out_reasoning.append(sv); };
            cbs.on_content = [&](std::string_view sv) { out_content.append(sv); };
            cbs.on_tool_call_start = [&](size_t idx, const std::string& id, const std::string& name) {
                MG_CHECK(idx == out_tools.size());
                out_tools.push_back(StreamedTool{id, name, "", 0, false});
            };
            cbs.on_tool_call_args = [&](size_t idx, std::string_view delta) {
                MG_CHECK(idx < out_tools.size());
                MG_CHECK(!out_tools[idx].ended);
                out_tools[idx].args.append(delta);
                ++out_tools[idx].delta_chunks;
            };
            cbs.on_tool_call_end = [&](size_t idx) {
                MG_CHECK(idx < out_tools.size());
                MG_CHECK(!out_tools[idx].ended);
                out_tools[idx].ended = true;
            };
            MuseGlimmerStreamParser parser(std::move(cbs));
            for (size_t pos = 0; pos < raw.size(); pos += step) {
                parser.feed(raw.substr(pos, std::min(step, raw.size() - pos)));
            }
            if (call_finish) parser.finish();
            MG_CHECK(parser.tool_call_count() == out_tools.size());
        };

        // 9a. Reasoning + commentary + rich multi-line tool call (quotes, <iostream>, bool/null,
        //     scalar-prefix string, JSON array/object, C++ braces fallback, split UTF-8 emoji)
        const std::string rich_raw =
            " to=self<|message|>Plan: write main.cpp 🚀<|eom|>"
            "<|start|>assistant to=commentary<|message|>Writing file now.<|eom|>"
            "<|start|>assistant to=write_file<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"write_file\">\n"
            "<atem:parameter name=\"path\">src/main.cpp</atem:parameter>\n"
            "<atem:parameter name=\"content\">#include <iostream>\n"
            "int main() {\n"
            "    std::cout << \"Hello 🚀\\n\";\n"
            "    return 0;\n"
            "}\n</atem:parameter>\n"
            "<atem:parameter name=\"overwrite\">true</atem:parameter>\n"
            "<atem:parameter name=\"dry_run\">false</atem:parameter>\n"
            "<atem:parameter name=\"note\">null</atem:parameter>\n"
            "<atem:parameter name=\"tag\">true_story</atem:parameter>\n"
            "<atem:parameter name=\"labels\">[\"cpp\",\"stream\"]</atem:parameter>\n"
            "<atem:parameter name=\"meta\">{\"v\":2}</atem:parameter>\n"
            "<atem:parameter name=\"snippet\">{ return 1; }</atem:parameter>\n"
            "<atem:parameter name=\"empty\"></atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eot|>";

        const auto ref = parse_muse_glimmer_response(rich_raw);
        for (size_t step : {size_t(1), size_t(3), size_t(7), size_t(64)}) {
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(rich_raw, step, true, r, c, tools);
            MG_CHECK(r == ref.reasoning_content);
            MG_CHECK(c == ref.content);
            MG_CHECK(tools.size() == 1);
            MG_CHECK(tools[0].name == "write_file");
            MG_CHECK(tools[0].ended);
            if (step <= 7) {
                // Must have streamed multiple incremental argument deltas (not 1 buffered dump)
                MG_CHECK(tools[0].delta_chunks > 15);
            }
            const auto got_args = nlohmann::json::parse(tools[0].args);
            const auto ref_args = nlohmann::json::parse(ref.tool_calls[0]["function"]["arguments"].get<std::string>());
            MG_CHECK(got_args == ref_args);
            MG_CHECK(got_args["overwrite"] == true);
            MG_CHECK(got_args["dry_run"] == false);
            MG_CHECK(got_args["note"].is_null());
            MG_CHECK(got_args["tag"] == "true_story");
            MG_CHECK(got_args["labels"] == nlohmann::json::array({"cpp", "stream"}));
            MG_CHECK(got_args["meta"] == nlohmann::json({{"v", 2}}));
            MG_CHECK(got_args["snippet"] == "{ return 1; }");
            MG_CHECK(got_args["empty"] == "");
        }

        // 9b. Multiple parallel tool calls + self-closing + plain <parameter> + zero-arg + raw JSON fallback
        const std::string multi_raw =
            " to=write<|message|><atem:function_calls>\n"
            "<atem:invoke name='write'>\n"
            "<atem:parameter name='path'>index.html</atem:parameter>\n"
            "<atem:parameter name = \"content\"><h1>Hello</h1></atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=write<|message|><atem:function_calls>\n"
            "<atem:parameter name=\"path\" value=\"style.css\" />\n"
            "<parameter name=\"content\">body {}</parameter>\n"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=list_files<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"list_files\"></atem:invoke>\n"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=write<|message|>{\"path\":\"app.js\",\"content\":\"console.log(1)\"}<|eot|>";
        {
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(multi_raw, 2, true, r, c, tools);
            MG_CHECK(r.empty());
            MG_CHECK(c.empty());
            MG_CHECK(tools.size() == 4);
            MG_CHECK(tools[0].name == "write" && nlohmann::json::parse(tools[0].args)["path"] == "index.html");
            MG_CHECK(tools[1].name == "write" && nlohmann::json::parse(tools[1].args)["path"] == "style.css");
            MG_CHECK(nlohmann::json::parse(tools[1].args)["content"] == "body {}");
            MG_CHECK(tools[2].name == "list_files" && nlohmann::json::parse(tools[2].args) == nlohmann::json::object());
            MG_CHECK(tools[3].name == "write" && nlohmann::json::parse(tools[3].args)["path"] == "app.js");
        }

        // 9c. Corrupt UTF-8 bytes inside streamed parameter must sanitize cleanly and parse as JSON
        {
            const std::string bad_utf8 =
                " to=get_weather<|message|><atem:function_calls>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Helsinki \xF0\x9F</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls><|eot|>";
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(bad_utf8, 1, true, r, c, tools);
            MG_CHECK(tools.size() == 1);
            const auto j = nlohmann::json::parse(tools[0].args);
            MG_CHECK(j["city"].is_string());
            // Re-dumping with strict UTF-8 handler must not throw
            (void)j.dump();
        }

        // 9d. Truncated tool call (e.g. max_tokens mid-argument) still closes cleanly into valid JSON
        {
            const std::string trunc =
                " to=write_file<|message|><atem:function_calls>\n"
                "<atem:invoke name=\"write_file\">\n"
                "<atem:parameter name=\"path\">a.py</atem:parameter>\n"
                "<atem:parameter name=\"content\">print(\"hello";
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(trunc, 3, true, r, c, tools);
            MG_CHECK(tools.size() == 1);
            MG_CHECK(tools[0].ended);
            const auto j = nlohmann::json::parse(tools[0].args);
            MG_CHECK(j["path"] == "a.py");
            MG_CHECK(j["content"] == "print(\"hello");
        }

        // 9e. Partial headers and trailing <atem suppression while streaming
        {
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(" to=self<|message|>Checking<atem:function_calls", 2, false, r, c, tools);
            MG_CHECK(r == "Checking" && c.empty() && tools.empty());
            run_stream(" to=user<|message|>Hello<atem", 2, false, r, c, tools);
            MG_CHECK(r.empty() && c == "Hello" && tools.empty());
        }

        // 9f. Literal <parameter> XML inside to=user prose must not trigger ATEM or drop text
        {
            const std::string xml_prose =
                " to=user<|message|>Example: <parameter name=\"x\">42</parameter> and trailing text.<|eot|>";
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(xml_prose, 3, true, r, c, tools);
            MG_CHECK(r.empty());
            MG_CHECK(tools.empty());
            MG_CHECK(c == "Example: <parameter name=\"x\">42</parameter> and trailing text.");
            const auto parsed = parse_muse_glimmer_response(xml_prose);
            MG_CHECK(parsed.tool_calls.empty() && parsed.content == c);
        }

        // 9g. Post-reasoning malformed text without <|message|> header falls back to content instead of dropping
        {
            const std::string post_reason =
                " to=self<|message|>Done thinking.<|eom|>Plain answer without header";
            std::string r, c;
            std::vector<StreamedTool> tools;
            run_stream(post_reason, 4, true, r, c, tools);
            MG_CHECK(r == "Done thinking.");
            MG_CHECK(c == "Plain answer without header");
            MG_CHECK(tools.empty());
        }
#undef MG_CHECK
    }

    std::printf("[test_muse_glimmer_chat] ALL PASSED\n");
    return 0;
}
