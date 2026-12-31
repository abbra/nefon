// Unit tests for HTTP server helpers (tool-call gating, tool_choice, usage, Anthropic mapping, SSE keep-alive). CPU only.

#include "server_helpers.hpp"
#include "http_common.hpp"
#include "web_ui.hpp"
#include "web_tools.hpp"
#include "session_policy.hpp"
#include "serve_cli.hpp"
#include "ngram_draft_matcher.hpp"
#include "preflight_doctor.hpp"
#include "video_ingest.hpp"
#include "json.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

json sample_tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"read_file","description":"Read file",
       "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
      {"type":"function","function":{"name":"write_file","description":"Write file",
       "parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}
    ])");
}

void test_p0_2_empty_tools_gating() {
    const std::string xml_prose =
        "Example:\n<tool_call>\n<function=demo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";

    // Non-stream gating with tools=[]
    {
        std::string clean;
        json calls;
        parse_tool_calls_if_enabled(xml_prose, clean, calls, json::array(), "call_");
        check(calls.is_array() && calls.empty(), "non-stream: tools=[] emits zero tool_calls");
        check(clean == xml_prose, "non-stream: tools=[] preserves literal <tool_call> prose");
    }

    // Non-stream gating with non-empty tools still parses
    {
        const std::string real_call =
            "<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n</function>\n</tool_call>";
        std::string clean;
        json calls;
        parse_tool_calls_if_enabled(real_call, clean, calls, sample_tools(), "call_");
        check(calls.size() == 1 && calls[0]["function"]["name"] == "read_file",
              "non-stream: non-empty tools parses <tool_call>");
        check(clean.empty(), "non-stream: parsed <tool_call> stripped from content");
    }

    // Stream parser with tools=[] passes through directly
    {
        ToolCallStreamParser parser(json::array(), "call_");
        check(!parser.enabled(), "stream: parser disabled when tools=[]");
        std::string out_text;
        std::vector<json> out_tools;
        // Feed char-by-char to exercise chunk boundaries
        for (char ch : xml_prose) {
            parser.feed(std::string(1, ch),
                        [&](const std::string& s) { out_text += s; },
                        [&](const json& tc) { out_tools.push_back(tc); });
        }
        parser.finish([&](const std::string& s) { out_text += s; },
                      [&](const json& tc) { out_tools.push_back(tc); });
        check(!parser.emitted_any_tool() && out_tools.empty(), "stream: tools=[] emits zero tool_calls");
        check(out_text == xml_prose, "stream: tools=[] preserves full literal <tool_call> prose");
    }

    // Stream parser with non-empty tools parses normally
    {
        ToolCallStreamParser parser(sample_tools(), "call_");
        check(parser.enabled(), "stream: parser enabled when tools non-empty");
        std::string out_text;
        std::vector<json> out_tools;
        const std::string mixed =
            "Reading now.\n<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n</function>\n</tool_call>";
        for (size_t i = 0; i < mixed.size(); i += 7) {
            parser.feed(mixed.substr(i, 7),
                        [&](const std::string& s) { out_text += s; },
                        [&](const json& tc) { out_tools.push_back(tc); });
        }
        parser.finish([&](const std::string& s) { out_text += s; },
                      [&](const json& tc) { out_tools.push_back(tc); });
        check(parser.emitted_any_tool() && out_tools.size() == 1, "stream: non-empty tools emits tool_call");
        check(out_text == "Reading now.\n", "stream: prose before <tool_call> preserved");
    }
}

void test_p0_1_tool_choice() {
    const json t2 = sample_tools();
    const json t1 = json::array({t2[0]});

    // Omitted / auto
    {
        auto s = parse_tool_choice(json::object(), t2, false);
        check(s.mode == ToolChoiceMode::Auto && !s.forces_tool() && s.forced_prefix().empty(),
              "tool_choice omitted defaults to Auto");
    }
    // OpenAI "none" clears tools
    {
        json tools = t2;
        auto s = parse_tool_choice(json{{"tool_choice", "none"}}, tools, false);
        apply_tool_choice_to_tools(s, tools);
        check(s.mode == ToolChoiceMode::None && tools.empty(), "OpenAI tool_choice='none' clears tools");
    }
    // Anthropic {"type":"none"} clears tools
    {
        json tools = t2;
        auto s = parse_tool_choice(json{{"tool_choice", {{"type", "none"}}}}, tools, true);
        apply_tool_choice_to_tools(s, tools);
        check(s.mode == ToolChoiceMode::None && tools.empty(), "Anthropic tool_choice={type:none} clears tools");
    }
    // OpenAI "required" with multiple tools -> "<tool_call>\n<function="
    {
        auto s = parse_tool_choice(json{{"tool_choice", "required"}}, t2, false);
        check(s.mode == ToolChoiceMode::Required && s.forced_prefix() == "<tool_call>\n<function=",
              "OpenAI tool_choice='required' (multi-tool) forces <tool_call>\\n<function=");
    }
    // OpenAI "required" with 1 tool promotes to Named
    {
        auto s = parse_tool_choice(json{{"tool_choice", "required"}}, t1, false);
        check(s.mode == ToolChoiceMode::Named && s.function_name == "read_file" &&
              s.forced_prefix() == "<tool_call>\n<function=read_file>\n",
              "tool_choice='required' with single tool promotes to Named");
    }
    // OpenAI named function
    {
        auto s = parse_tool_choice(
            json{{"tool_choice", {{"type", "function"}, {"function", {{"name", "write_file"}}}}}}, t2, false);
        check(s.mode == ToolChoiceMode::Named && s.function_name == "write_file" &&
              s.forced_prefix() == "<tool_call>\n<function=write_file>\n",
              "OpenAI named tool_choice forces specific function prefix");
    }
    // Anthropic {"type":"any"} and {"type":"tool","name":"read_file"}
    {
        auto s_any = parse_tool_choice(json{{"tool_choice", {{"type", "any"}}}}, t2, true);
        check(s_any.mode == ToolChoiceMode::Required && s_any.forced_prefix() == "<tool_call>\n<function=",
              "Anthropic tool_choice={type:any} forces tool call");
        auto s_named = parse_tool_choice(json{{"tool_choice", {{"type", "tool"}, {"name", "read_file"}}}}, t2, true);
        check(s_named.mode == ToolChoiceMode::Named && s_named.forced_prefix() == "<tool_call>\n<function=read_file>\n",
              "Anthropic tool_choice={type:tool,name:...} forces named function");
    }
    // Unknown tool name throws
    {
        bool threw = false;
        try {
            (void)parse_tool_choice(
                json{{"tool_choice", {{"type", "function"}, {"function", {{"name", "nonexistent"}}}}}}, t2, false);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "tool_choice with unknown tool name throws error");
    }
    // Required with empty tools throws
    {
        bool threw = false;
        try {
            (void)parse_tool_choice(json{{"tool_choice", "required"}}, json::array(), false);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "tool_choice='required' with empty tools throws error");
    }
    // Streaming parser accepts prefilled forced prefix + model continuation cleanly
    {
        ToolCallStreamParser parser(t2, "call_");
        std::string out_text;
        std::vector<json> out_tools;
        parser.feed("<tool_call>\n<function=read_file>\n",
                    [&](const std::string& s) { out_text += s; },
                    [&](const json& tc) { out_tools.push_back(tc); });
        check(parser.in_call() && out_tools.empty() && out_text.empty(),
              "prefilled forced prefix enters in_call without emitting prose");
        parser.feed("<parameter=path>\n/etc/hosts\n</parameter>\n</function>\n</tool_call>",
                    [&](const std::string& s) { out_text += s; },
                    [&](const json& tc) { out_tools.push_back(tc); });
        parser.finish([&](const std::string& s) { out_text += s; },
                      [&](const json& tc) { out_tools.push_back(tc); });
        check(out_tools.size() == 1 && out_tools[0]["function"]["name"] == "read_file",
              "forced prefix + model suffix parses complete streamed tool_call");
    }
    // Streaming parser preserves literal </parameter> and </tool_call> inside content
    {
        ToolCallStreamParser parser(t2, "call_");
        std::string out_text;
        std::vector<json> out_tools;
        const std::string payload =
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/t.txt\n</parameter>\n"
            "<parameter=content>\nline1\ntag=</parameter>\nclose=</tool_call>\nline4\n</parameter>\n"
            "</function>\n</tool_call>";
        for (size_t i = 0; i < payload.size(); i += 5) {
            parser.feed(payload.substr(i, 5),
                        [&](const std::string& s) { out_text += s; },
                        [&](const json& tc) { out_tools.push_back(tc); });
        }
        parser.finish([&](const std::string& s) { out_text += s; },
                      [&](const json& tc) { out_tools.push_back(tc); });
        check(out_tools.size() == 1 && out_text.empty(), "stream: embedded </parameter> and </tool_call> yields 1 tool");
        if (out_tools.size() == 1) {
            auto a = json::parse(out_tools[0]["function"]["arguments"].get<std::string>());
            check(a["content"] == "line1\ntag=</parameter>\nclose=</tool_call>\nline4",
                  "stream: embedded closing tags preserved verbatim");
        }
    }
}

void test_p1_2_openai_usage_cached() {
    const json u = make_openai_usage(11345, 120, 11249);
    check(u["prompt_tokens"] == 11345 && u["completion_tokens"] == 120 && u["total_tokens"] == 11465,
          "usage basic token totals match");
    check(u.contains("prompt_tokens_details") &&
          u["prompt_tokens_details"]["cached_tokens"] == 11249,
          "usage exposes prompt_tokens_details.cached_tokens");

    const json u_zero = make_openai_usage(500, 10, 0);
    check(u_zero["prompt_tokens_details"]["cached_tokens"] == 0,
          "usage reports 0 cached_tokens on cold prefill");

    const json u_clamp = make_openai_usage(100, 5, 250);
    check(u_clamp["prompt_tokens_details"]["cached_tokens"] == 100,
          "usage clamps cached_tokens to prompt_tokens");
}

void test_p1_3_photon_threshold_cli() {
    // Default threshold stays 8192
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt = parse_serve_cli(3, argv);
        check(opt.ecfg.photon_threshold == 8192 && opt.scfg.photon_threshold == 8192 && opt.unknown_flags.empty(),
              "CLI default photon_threshold is 8192");
    }
    // Custom --photon-threshold 65536
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--photon", "/tmp/p.hfp", "--photon-threshold", "65536"};
        auto opt = parse_serve_cli(7, argv);
        check(opt.ecfg.load_photon && opt.ecfg.photon_threshold == 65536 &&
              opt.scfg.photon_threshold == 65536 && opt.unknown_flags.empty(),
              "CLI --photon-threshold 65536 sets engine and server config");
    }
    // Invalid --photon-threshold 0 throws
    {
        bool threw = false;
        try {
            const char* argv[] = {"nefon-serve", "--photon-threshold", "0"};
            (void)parse_serve_cli(3, argv);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "CLI --photon-threshold 0 throws invalid_argument");
    }
    // Custom --photon-lazy-bursts 0 and --photon-lazy-tiles 4
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--photon", "/tmp/p.hfp",
                              "--photon-lazy-bursts", "0", "--photon-lazy-tiles", "4"};
        auto opt = parse_serve_cli(9, argv);
        check(opt.ecfg.photon_lazy_bursts == 0 && opt.ecfg.photon_lazy_tiles == 4 && opt.unknown_flags.empty(),
              "CLI --photon-lazy-bursts 0 --photon-lazy-tiles 4 parsed cleanly");
    }
    // Invalid --photon-lazy-bursts -1 and --photon-lazy-tiles 0 throw
    {
        bool threw_b = false, threw_t = false;
        try { const char* argv[] = {"nefon-serve", "--photon-lazy-bursts", "-1"}; (void)parse_serve_cli(3, argv); }
        catch (const std::exception&) { threw_b = true; }
        try { const char* argv[] = {"nefon-serve", "--photon-lazy-tiles", "0"}; (void)parse_serve_cli(3, argv); }
        catch (const std::exception&) { threw_t = true; }
        check(threw_b && threw_t, "CLI invalid --photon-lazy-bursts/-tiles throws invalid_argument");
    }
    // Issue #24: --photon-tail-exact & entropy-gate CLI defaults and overrides
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt = parse_serve_cli(3, argv);
        check(opt.ecfg.photon_tail_exact == 0 && opt.ecfg.photon_entropy_gate == true &&
              std::abs(opt.ecfg.photon_entropy_tau_mid - 1.22f) < 1e-5f &&
              std::abs(opt.ecfg.photon_entropy_tau_high - 1.36f) < 1e-5f &&
              opt.unknown_flags.empty(),
              "CLI defaults for Issue #24 --photon-tail-exact and entropy gate");
    }
    {
        const char* argv[] = {
            "nefon-serve", "--model", "/tmp/m", "--photon", "/tmp/p.hfp",
            "--photon-tail-exact", "3072", "--no-photon-entropy-gate",
            "--photon-entropy-tau-mid", "0.55", "--photon-entropy-tau-high", "0.90"
        };
        auto opt = parse_serve_cli(12, argv);
        check(opt.ecfg.photon_tail_exact == 3072 && opt.ecfg.photon_entropy_gate == false &&
              std::abs(opt.ecfg.photon_entropy_tau_mid - 0.55f) < 1e-5f &&
              std::abs(opt.ecfg.photon_entropy_tau_high - 0.90f) < 1e-5f &&
              opt.unknown_flags.empty(),
              "CLI --photon-tail-exact / --no-photon-entropy-gate / --photon-entropy-tau-* parsed cleanly");
    }
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--no-photon-entropy-gate", "--photon-entropy-gate"};
        auto opt = parse_serve_cli(5, argv);
        check(opt.ecfg.photon_entropy_gate == true && opt.unknown_flags.empty(),
              "CLI --photon-entropy-gate re-enables entropy gate");
    }
    {
        bool threw_tail = false, threw_mid = false, threw_hi = false;
        try { const char* argv[] = {"nefon-serve", "--photon-tail-exact", "128"}; (void)parse_serve_cli(3, argv); }
        catch (const std::exception&) { threw_tail = true; }
        try { const char* argv[] = {"nefon-serve", "--photon-entropy-tau-mid", "-0.1"}; (void)parse_serve_cli(3, argv); }
        catch (const std::exception&) { threw_mid = true; }
        try { const char* argv[] = {"nefon-serve", "--photon-entropy-tau-high", "5.0"}; (void)parse_serve_cli(3, argv); }
        catch (const std::exception&) { threw_hi = true; }
        check(threw_tail && threw_mid && threw_hi,
              "CLI invalid --photon-tail-exact / --photon-entropy-tau-* throws invalid_argument");
    }
}

void test_p1_5_models_context_length() {
    // Without override: uses engine capacity
    {
        const json r = make_models_response("qwen4-35b", 131072, 0, 1700000000);
        check(r["object"] == "list" && r["data"].size() == 1, "/v1/models returns list with 1 model");
        const auto& m = r["data"][0];
        check(m["id"] == "qwen4-35b" && m["context_length"] == 131072 && m["max_model_len"] == 131072,
              "/v1/models exposes engine context_length and max_model_len");
    }
    // With smaller --max-context override: clamps down
    {
        const json r = make_models_response("qwen4-35b", 262144, 65536, 1700000000);
        const auto& m = r["data"][0];
        check(m["context_length"] == 65536 && m["max_model_len"] == 65536,
              "/v1/models respects smaller --max-context override");
    }
    // With larger --max-context override: never advertises more than engine capacity
    {
        const json r = make_models_response("qwen4-35b", 65536, 262144, 1700000000);
        const auto& m = r["data"][0];
        check(m["context_length"] == 65536 && m["max_model_len"] == 65536,
              "/v1/models does not exceed engine capacity when override is larger");
    }
}

void test_p2_1_default_max_tokens_cli() {
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt = parse_serve_cli(3, argv);
        check(opt.scfg.default_max_tokens == 4096 && opt.scfg.cap_max_tokens == 32768,
              "CLI default_max_tokens stays 4096 by default");
    }
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--default-max-tokens", "8192"};
        auto opt = parse_serve_cli(5, argv);
        check(opt.scfg.default_max_tokens == 8192 && opt.scfg.cap_max_tokens == 32768 && opt.unknown_flags.empty(),
              "CLI --default-max-tokens 8192 updates server config");
    }
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--default-max-tokens", "49152"};
        auto opt = parse_serve_cli(5, argv);
        check(opt.scfg.default_max_tokens == 49152 && opt.scfg.cap_max_tokens == 49152,
              "CLI --default-max-tokens > 32768 raises cap_max_tokens accordingly");
    }
    {
        bool threw = false;
        try {
            const char* argv[] = {"nefon-serve", "--default-max-tokens", "0"};
            (void)parse_serve_cli(3, argv);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "CLI --default-max-tokens 0 throws invalid_argument");
    }
}

void test_p2_3_anthropic_parity() {
    // 1. thinking.budget_tokens
    {
        const json b = {{"thinking", {{"type", "enabled"}, {"budget_tokens", 1024}}}};
        check(resolve_anthropic_think_budget(b, -1) == 1024,
              "Anthropic thinking.budget_tokens overrides default server think_budget");
        const json b_adaptive = {{"thinking", {{"type", "adaptive"}}}};
        check(resolve_anthropic_think_budget(b_adaptive, 512) == 512,
              "Anthropic thinking without budget_tokens falls back to server default");
    }
    // 2. output_config.effort -> ChatEncodeOptions.reasoning_effort + enable_thinking
    {
        const json b_max = {{"thinking", {{"type", "adaptive"}}}, {"output_config", {{"effort", "max"}}}};
        auto opts = parse_anthropic_think_opts(b_max);
        check(opts.enable_thinking.has_value() && *opts.enable_thinking == true && opts.reasoning_effort == "max",
              "Anthropic thinking=adaptive + output_config.effort=max maps cleanly");
        check(Qwen4ChatEncoder::normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort) == "xhigh",
              "output_config.effort=max normalizes to Qwen4 xhigh");

        const json b_low = {{"output_config", {{"effort", "LOW"}}}};
        auto opts_low = parse_anthropic_think_opts(b_low);
        check(opts_low.enable_thinking.has_value() && *opts_low.enable_thinking == true &&
              Qwen4ChatEncoder::normalize_thinking_controls(opts_low.enable_thinking, opts_low.reasoning_effort) == "low",
              "Anthropic output_config.effort=LOW enables thinking at low effort");

        const json b_none = json::object();
        auto opts_def = parse_anthropic_think_opts(b_none);
        check(opts_def.enable_thinking.has_value() && *opts_def.enable_thinking == false,
              "Anthropic default without thinking/effort keeps enable_thinking=false");
    }
    // 3. tool_result.is_error preserved
    {
        const json req = {
            {"messages", {{
                {"role", "user"},
                {"content", {
                    {{"type", "tool_result"}, {"tool_use_id", "toolu_1"}, {"is_error", true}, {"content", "FileNotFoundError: /tmp/x"}},
                    {{"type", "tool_result"}, {"tool_use_id", "toolu_2"}, {"is_error", false}, {"content", "ok"}}
                }}
            }}}
        };
        json o_msgs, o_tools;
        convert_anthropic_to_openai(req, o_msgs, o_tools);
        check(o_msgs.size() == 2, "Anthropic tool_result blocks map to 2 tool messages");
        check(o_msgs[0]["content"] == "[tool error] FileNotFoundError: /tmp/x",
              "Anthropic tool_result is_error=true prefixes [tool error]");
        check(o_msgs[1]["content"] == "ok",
              "Anthropic tool_result is_error=false keeps content clean");
    }
    // 4. seed parsing
    {
        check(parse_request_seed(json{{"seed", 42}}, 999) == 42ULL,
              "Anthropic seed integer is honored");
        check(parse_request_seed(json::object(), 999) == 999ULL,
              "Missing seed uses fallback");
    }
}

void test_p2_4_sse_keep_alive() {
    ToolCallStreamParser p(sample_tools(), "call_");
    std::string content;
    json emitted = json::array();
    auto on_txt = [&](const std::string& t) { content += t; };
    auto on_tc = [&](const json& tc) { emitted.push_back(tc); };

    check(!p.is_buffering(), "ToolCallStreamParser starts not buffering");
    p.feed("hello <tool_call>\n<function=read_file>\n<parameter=path>\n", on_txt, on_tc);
    check(p.is_buffering(), "ToolCallStreamParser enters buffering inside <tool_call>");

    SseKeepAlive ka(1000, 2000);
    check(!ka.due(2500, p.is_buffering()), "keep-alive not due before interval");
    check(!ka.due(5000, false), "keep-alive not due when not buffering");
    check(ka.due(3000, p.is_buffering()), "keep-alive due once interval elapses while buffering");
    ka.mark_emitted(3000);
    check(!ka.due(4999, p.is_buffering()), "keep-alive resets timer after ping");
    check(ka.due(5000, p.is_buffering()), "keep-alive fires again on next interval");

    p.feed("/tmp/a\n</parameter>\n</function>\n</tool_call>", on_txt, on_tc);
    check(!p.is_buffering() && emitted.size() == 1,
          "ToolCallStreamParser exits buffering once </tool_call> completes");
    check(std::string(SseKeepAlive::openai_ping_frame()) == ": ping\n\n",
          "OpenAI SSE keep-alive uses RFC 8895 comment frame");
    check(std::string(SseKeepAlive::anthropic_ping_frame()) == "event: ping\ndata: {\"type\":\"ping\"}\n\n",
          "Anthropic SSE keep-alive uses official ping event frame");
}

void test_stream_parser_hardening() {
    // 1. Nested <tool_call>...</tool_call> inside write_file content streamed byte-by-byte!
    {
        const json t = json::parse(R"([
          {"type":"function","function":{"name":"write_file","description":"",
           "parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}
        ])");
        const std::string inner =
            "Doc:\n<tool_call>\n<function=demo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n"
            "Second:\n<tool_call>\n<function=demo2>\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call>\nEnd";
        const std::string stream =
            "Prose before. <tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/nested.md\n</parameter>\n"
            "<parameter=content>\n" + inner + "\n</parameter>\n</function>\n</tool_call> Prose after.";

        ToolCallStreamParser p(t, "call_");
        std::string content;
        json emitted = json::array();
        auto on_txt = [&](const std::string& s) { content += s; };
        auto on_tc = [&](const json& tc) { emitted.push_back(tc); };

        // Feed in 3-byte slices to stress partial tag boundaries
        for (size_t i = 0; i < stream.size(); i += 3) {
            p.feed(stream.substr(i, 3), on_txt, on_tc);
        }
        p.finish(on_txt, on_tc);

        check(emitted.size() == 1, "streaming parser emits exactly 1 call for 2 nested <tool_call> snippets");
        if (emitted.size() == 1) {
            auto a = json::parse(emitted[0]["function"]["arguments"].get<std::string>());
            check(a["path"] == "/tmp/nested.md" && a["content"] == inner,
                  "streaming parser preserves nested <tool_call> snippets verbatim across 3-byte chunks");
        }
        check(content == "Prose before.  Prose after.", "streaming parser preserves prose before and after call");
    }

    // 2. Truncated stream (max_tokens cutoff mid-parameter) MUST NOT emit broken partial tool call
    {
        ToolCallStreamParser p(sample_tools(), "call_");
        std::string content;
        json emitted = json::array();
        p.feed("<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hosts",
               [&](const std::string& s) { content += s; },
               [&](const json& tc) { emitted.push_back(tc); });
        p.finish([&](const std::string& s) { content += s; },
                 [&](const json& tc) { emitted.push_back(tc); });
        check(emitted.empty() && !p.emitted_any_tool(),
              "streaming finish() does NOT emit truncated mid-parameter tool call");
        check(content.find("<tool_call>") != std::string::npos,
              "streaming finish() flushes truncated block as raw content so finish_reason=length survives");
    }

    // 3. Complete </function> at EOF missing only </tool_call> DOES recover in finish()
    {
        ToolCallStreamParser p(sample_tools(), "call_");
        std::string content;
        json emitted = json::array();
        p.feed("<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n</function>",
               [&](const std::string& s) { content += s; },
               [&](const json& tc) { emitted.push_back(tc); });
        p.finish([&](const std::string& s) { content += s; },
                 [&](const json& tc) { emitted.push_back(tc); });
        check(emitted.size() == 1 && p.emitted_any_tool(),
              "streaming finish() recovers complete </function> missing only trailing </tool_call>");
    }
}

void test_parallel_tool_cap_and_helpers() {
    // 1. OpenAI parallel_tool_calls & Anthropic disable_parallel_tool_use
    check(parse_allow_parallel_tool_calls(json::object(), false) == true, "OpenAI default parallel_tool_calls=true");
    check(parse_allow_parallel_tool_calls(json{{"parallel_tool_calls", false}}, false) == false,
          "OpenAI parallel_tool_calls=false respected");
    check(parse_allow_parallel_tool_calls(json::object(), true) == true, "Anthropic default parallel_tool_use=true");
    check(parse_allow_parallel_tool_calls(json{{"tool_choice", {{"type", "auto"}, {"disable_parallel_tool_use", true}}}}, true) == false,
          "Anthropic disable_parallel_tool_use=true respected");

    // 2. Non-stream cap
    json tcs = json::array({{{"id", "c1"}}, {{"id", "c2"}}, {{"id", "c3"}}});
    enforce_tool_call_cap(tcs, false);
    check(tcs.size() == 1 && tcs[0]["id"] == "c1", "enforce_tool_call_cap trims to 1 call");

    // 3. Streaming parser max_tools=1 cap
    {
        ToolCallStreamParser p(sample_tools(), "call_", true, 1);
        std::string content;
        json emitted = json::array();
        std::string two_calls =
            "<tool_call><function=read_file><parameter=path>/a</parameter></function></tool_call>"
            "<tool_call><function=read_file><parameter=path>/b</parameter></function></tool_call>";
        p.feed(two_calls,
               [&](const std::string& s) { content += s; },
               [&](const json& tc) { emitted.push_back(tc); });
        p.finish([&](const std::string& s) { content += s; },
                 [&](const json& tc) { emitted.push_back(tc); });
        check(emitted.size() == 1 && p.reached_tool_cap(),
              "ToolCallStreamParser(max_tools=1) emits exactly 1 call and sets reached_tool_cap()");
    }

    // 4. ThinkBudget short max_tokens headroom
    check(compute_think_budget_limit(true, 1024, 128) == 43, "ThinkBudget max_tokens=128 cfg=1024 -> limit=43 (2/3 reserved for answer/tool)");
    check(compute_think_budget_limit(true, 0, 192) == 64, "ThinkBudget max_tokens=192 -> limit=64");
    check(compute_think_budget_limit(true, 0, 256) == 86, "ThinkBudget max_tokens=256 -> limit=86");
    check(compute_think_budget_limit(true, 0, 1024) == 512, "ThinkBudget max_tokens=1024 auto -> limit=512");
    check(compute_think_budget_limit(true, 900, 1024) == 768, "ThinkBudget max_tokens=1024 cfg=900 -> capped at 768");
    check(compute_think_budget_limit(true, -1, 1024) == 0, "ThinkBudget cfg=-1 disabled");
    check(compute_think_budget_limit(false, 0, 1024) == 0, "ThinkBudget start_in_think=false disabled");

    // 5. StreamingStopWindow exact prefix hold-back & zero partial-stop leakage
    {
        StreamingStopWindow sw({"<END>", "STOP_HERE"});
        std::string safe;
        check(!sw.feed("hello world ", safe) && safe == "hello world ", "StopWindow passes non-stop chunk immediately");
        check(!sw.feed("part <EN", safe) && safe == "part ", "StopWindow holds back partial '<EN' prefix");
        check(sw.feed("D> trailing", safe) && safe.empty(), "StopWindow catches cross-chunk <END> with zero leaked prefix");

        StreamingStopWindow sw2({"STOP_HERE"});
        std::string out2;
        check(!sw2.feed("ALPHA_ONE STOP", safe), "StopWindow holds back 'STOP' prefix");
        out2 += safe;
        check(sw2.feed("_HERE ALPHA_TWO", safe), "StopWindow triggers on '_HERE'");
        out2 += safe;
        check(out2 == "ALPHA_ONE ", "StopWindow emits exact 'ALPHA_ONE ' with zero leaked 'STOP'");

        StreamingStopWindow sw3({"STOP_HERE"});
        std::string out3;
        check(!sw3.feed("hello STOP", safe), "StopWindow holds back trailing 'STOP'");
        out3 += safe;
        out3 += sw3.flush();
        check(out3 == "hello STOP", "StopWindow flush() restores non-matching partial prefix at EOS");
    }

    // 6. preserve_anthropic_tool_input_order keeps exact key order
    {
        std::string raw_body = R"({
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "write_file",
                     "input": {"z_key": 1, "a_key": 2, "m_key": 3}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}
                ]}
            ]
        })";
        json body = json::parse(raw_body);
        json o_msgs, tools;
        convert_anthropic_to_openai(body, o_msgs, tools);
        preserve_anthropic_tool_input_order(raw_body, o_msgs);
        std::string args = o_msgs[1]["tool_calls"][0]["function"]["arguments"].get<std::string>();
        check(args == R"({"z_key":1,"a_key":2,"m_key":3})",
              "preserve_anthropic_tool_input_order preserves z_key -> a_key -> m_key");
    }
}

void test_session_guest_policy() {
    // T8 scenario: 5000-token active session, 40-token title guest -> MUST protect
    check(should_run_as_guest(5000, 40, 64, 8192, 0) == true,
          "guest policy protects 5000-token session against 40-token title helper");
    // Hermes long session (32K) + 1500-token summarizer -> MUST protect
    check(should_run_as_guest(32000, 1500, 2500, 8192, 0) == true,
          "guest policy protects 32K session against 1500-token side request");
    // Short 341-token session + 709-token Hermes multi-turn -> MUST NOT hold short session hostage
    check(should_run_as_guest(341, 709, 1500, 8192, 0) == false,
          "guest policy lets 709-token conversation replace 341-token short session");
    // 2161-token session + 6840-token new conversation -> MUST take over
    check(should_run_as_guest(2161, 6840, 7050, 8192, 0) == false,
          "guest policy lets larger 6840-token conversation replace 2161-token session");
    // 4000-token session + 2500-token new conversation (> half session) -> MUST take over
    check(should_run_as_guest(4000, 2500, 3000, 8192, 0) == false,
          "guest policy lets >=50%-sized new conversation replace old session");
    // 3 consecutive unrelated guests -> 4th takes over stale session
    check(should_run_as_guest(10000, 500, 1000, 8192, 2) == true,
          "guest policy protects up to 3rd consecutive guest");
    check(should_run_as_guest(10000, 500, 1000, 8192, 3) == false,
          "guest policy yields stale session after 3 consecutive unrelated guests");
}

void test_adaptive_spec_controller() {
    // 1. Overhead steps (CUDA graph capture / LazyPHOTON refresh) never poison k_ms or m1_ms_per_tok
    {
        AdaptiveSpecController sc;
        sc.init(true, 5, 0.6f, 4096, /*deterministic=*/false, /*prior_m1_ms=*/6.2f);
        check(sc.m1_seeded && std::abs(sc.m1_ms_per_tok - 6.2f) < 0.01f,
              "prior_m1_ms seeds controller immediately");
        const float orig_k2 = sc.k_ms[2];
        // Flagged overhead step (e.g. 140ms LazyPHOTON refresh)
        sc.observe_spec(1, 2, 140.0, /*step_had_overhead=*/true);
        check(!sc.spec_seeded[2] && std::abs(sc.k_ms[2] - orig_k2) < 0.01f,
              "flagged overhead spec step does not seed or distort k_ms");
        // Unflagged transient spike > 4x m1_ms_per_tok (40ms > 24.8ms) also rejected before seeding
        sc.observe_spec(1, 2, 40.0, /*step_had_overhead=*/false);
        check(!sc.spec_seeded[2],
              "unflagged >4x M=1 spike rejected before spec_seeded");
        // Normal steady-state step seeds cleanly
        sc.observe_spec(1, 2, 11.2, /*step_had_overhead=*/false);
        check(sc.spec_seeded[2] && std::abs(sc.k_ms[2] - 11.2f) < 0.01f,
              "normal steady-state step seeds k_ms accurately");
        // Flagged M=1 overhead (graph capture 180ms) does not poison m1_ms_per_tok
        sc.observe_m1(180.0, /*step_had_overhead=*/true);
        check(std::abs(sc.m1_ms_per_tok - 6.2f) < 0.01f,
              "flagged overhead M=1 step does not poison m1_ms_per_tok");
    }

    // 2. Deterministic mode (explicit seed, T > 0): immune to wall-clock jitter
    {
        AdaptiveSpecController a, b;
        a.init(true, 5, 0.6f, 1024, /*deterministic=*/true, 5.8f);
        b.init(true, 5, 0.6f, 1024, /*deterministic=*/true, 5.8f);
        const int acc_seq[] = {0, 1, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2};
        bool identical = true;
        for (int i = 0; i < 16; ++i) {
            if (a.use_spec != b.use_spec || a.cur_k != b.cur_k) identical = false;
            if (a.use_spec) {
                a.observe_spec(acc_seq[i], acc_seq[i] + 1, 8.5, false);
                b.observe_spec(acc_seq[i], acc_seq[i] + 1, 21.0, false); // wildly different latency!
            } else {
                a.observe_m1(5.5, false);
                b.observe_m1(14.0, false);
            }
        }
        check(identical, "deterministic mode makes identical spec/M1 decisions despite wall-clock jitter");
    }

    // 3. Non-deterministic mode falls back to M=1 when spec true_ms_per_tok > 1.03x M=1 and recovers
    {
        AdaptiveSpecController sc;
        sc.init(true, 5, 0.6f, 4096, /*deterministic=*/false, 6.0f);
        for (int i = 0; i < 8; ++i) {
            sc.observe_spec(0, 1, 11.5, false); // 11.5 ms/tok >> 6.0 ms/tok
        }
        check(!sc.use_spec && sc.m1_cooldown == 10,
              "low-acc spec cleanly falls back to M=1 cooldown");
        for (int i = 0; i < 10; ++i) sc.observe_m1(6.0, false);
        check(sc.use_spec && sc.cur_k == 2,
              "controller re-enables spec at K=2 after M=1 cooldown expires");
        // Phase transition (e.g. closing </think>) exits M=1 cooldown immediately
        for (int i = 0; i < 8; ++i) sc.observe_spec(0, 1, 11.5, false);
        check(!sc.use_spec && sc.m1_cooldown == 14 && sc.m1_backoff == 18,
              "M=1 backoff caps smoothly at 18");
        sc.notify_phase_transition();
        check(sc.use_spec && sc.m1_cooldown == 0 && sc.cur_k == 3 && sc.m1_backoff == 10,
              "notify_phase_transition re-enables spec immediately");
    }

    // 4. Context-length bucket boundaries keep short/5K M=1 calibrations isolated from 32K..256K runs
    {
        check(AdaptiveSpecController::context_bucket(0) == 0 &&
              AdaptiveSpecController::context_bucket(2047) == 0 &&
              AdaptiveSpecController::context_bucket(2048) == 1 &&
              AdaptiveSpecController::context_bucket(32767) == 1 &&
              AdaptiveSpecController::context_bucket(32768) == 2 &&
              AdaptiveSpecController::context_bucket(127999) == 2 &&
              AdaptiveSpecController::context_bucket(128000) == 3 &&
              AdaptiveSpecController::context_bucket(262144) == 3,
              "context_bucket partitions <2K, 2K..32K, 32K..128K, >=128K cleanly");
    }
}

void test_photon_dsa_and_prefill_cli() {
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--photon", "/tmp/p.hfp",
                              "--prefill-profile", "photon-dsa"};
        auto opt = parse_serve_cli(7, argv);
        check(opt.prefill_profile == "photon-dsa" && opt.unknown_flags.empty(),
              "CLI --prefill-profile photon-dsa parsed cleanly");
    }
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--photon", "/tmp/p.hfp",
                              "--prefill-profile", "lossless", "--photon-dsa",
                              "--photon-dsa-min-tail", "12288", "--photon-dsa-budget", "72",
                              "--photon-dsa-turn-budget", "72", "--photon-dsa-max-coh", "2",
                              "--photon-comp-bias", "2.0", "--prefill-chunk", "2048",
                              "--exl3-cublas", "3", "--moe-fused-gather", "--moe-tile-m", "32"};
        auto opt = parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        check(opt.photon_dsa == 1 && opt.photon_dsa_min_tail == 12288 &&
              opt.photon_dsa_budget == 72 && opt.photon_dsa_turn_budget == 72 &&
              opt.photon_dsa_max_coh == 2 && opt.prefill_chunk == 2048 &&
              opt.exl3_cublas_mode == 3 && opt.moe_fused_gather == 1 &&
              opt.moe_tile_m == 32 && opt.unknown_flags.empty(),
              "CLI individual PHOTON-DSA & prefill optimization flags parsed cleanly");
    }
    {
        bool bad_prof = false, bad_cublas = false;
        try { const char* argv[] = {"nefon-serve", "--prefill-profile", "invalid"}; (void)parse_serve_cli(3, argv); }
        catch (const std::invalid_argument&) { bad_prof = true; }
        try { const char* argv[] = {"nefon-serve", "--exl3-cublas", "9"}; (void)parse_serve_cli(3, argv); }
        catch (const std::invalid_argument&) { bad_cublas = true; }
        check(bad_prof && bad_cublas, "CLI invalid --prefill-profile / --exl3-cublas throws invalid_argument");
    }
}

void test_multimodal_cli_and_anthropic_blocks() {
    // --- CLI: secure defaults, explicit opt-ins, validation -----------------
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt = parse_serve_cli(3, argv);
        check(opt.scfg.vision_enabled && opt.scfg.vision_max_attachments == 16 &&
                  !opt.scfg.vision_allow_http && !opt.scfg.vision_allow_local_files &&
                  opt.scfg.cap_max_tokens == 32768,
              "CLI multimodal defaults: vision on, 16 attachments, no http, no local files");
        const char* argv2[] = {"nefon-serve", "--model", "/tmp/m", "--no-vision",
                               "--vision-max-attachments", "3", "--vision-allow-http",
                               "--vision-allow-local-files", "--cap-max-tokens", "777"};
        auto o2 = parse_serve_cli(static_cast<int>(sizeof(argv2) / sizeof(argv2[0])), argv2);
        check(!o2.scfg.vision_enabled && o2.scfg.vision_max_attachments == 3 &&
                  o2.scfg.vision_allow_http && o2.scfg.vision_allow_local_files &&
                  o2.scfg.cap_max_tokens == 777 && o2.unknown_flags.empty(),
              "CLI --no-vision/--vision-max-attachments/--vision-allow-*/--cap-max-tokens parsed cleanly");
        bool bad_n = false;
        try { const char* argv3[] = {"nefon-serve", "--vision-max-attachments", "0"}; (void)parse_serve_cli(3, argv3); }
        catch (const std::invalid_argument&) { bad_n = true; }
        check(bad_n, "CLI --vision-max-attachments 0 throws invalid_argument");
    }
    // --- Anthropic: image/video blocks must survive conversion --------------
    {
        const json img = {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/png"}, {"data", "iVBOR"}}}};
        const json vid = {{"type", "video"}, {"source", {{"type", "base64"}, {"media_type", "video/mp4"}, {"data", "AAAA"}}}};
        const json req = json::parse(R"({"messages":[{"role":"user","content":[
            {"type":"text","text":"first"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBOR"}},
            {"type":"text","text":"second"},
            {"type":"video","source":{"type":"base64","media_type":"video/mp4","data":"AAAA"}}]}]})");
        json o_msgs, o_tools;
        convert_anthropic_to_openai(req, o_msgs, o_tools);
        bool ok = o_msgs.size() == 1 && o_msgs[0]["content"].is_array() && o_msgs[0]["content"].size() == 4;
        if (ok) {
            const auto& c = o_msgs[0]["content"];
            ok = c[0] == json({{"type", "text"}, {"text", "first"}}) && c[1] == img &&
                 c[2] == json({{"type", "text"}, {"text", "second"}}) && c[3] == vid;
        }
        check(ok, "Anthropic text/image/text/video blocks are preserved in order");
        check(ok && count_visual_blocks(o_msgs) == 2, "count_visual_blocks sees the 2 visual blocks");
    }
    // --- Anthropic: text-only user message is unchanged (string content) ----
    {
        const json req = json::parse(R"({"messages":[{"role":"user","content":[
            {"type":"text","text":"a"},{"type":"text","text":"b"}]}]})");
        json o_msgs, o_tools;
        convert_anthropic_to_openai(req, o_msgs, o_tools);
        check(o_msgs.size() == 1 && o_msgs[0]["content"].is_string() && o_msgs[0]["content"] == "a\nb",
              "Anthropic text-only content still collapses to a string");
        check(count_visual_blocks(o_msgs) == 0, "count_visual_blocks ignores text-only requests");
    }
}

void test_mmap_memory_cli() {
    const char* argv[] = {
        "nefon-serve", "--model", "/tmp/m", "--mmap-ngram",
        "--prefix-ring-gib", "4", "--prefix-ring-file", "/tmp/ring.bin"
    };
    auto opt = parse_serve_cli(8, argv);
    check(opt.unknown_flags.empty() && opt.ecfg.mmap_ngram &&
          opt.ecfg.alloc_prefix_ring && opt.ecfg.prefix_ring_gib == 4 &&
          opt.ecfg.prefix_ring_file == "/tmp/ring.bin",
          "CLI --mmap-ngram and --prefix-ring-file parsed cleanly");

    const char* argv_l3[] = {
        "nefon-serve", "--model", "/tmp/m", "--prefix-kv-pct", "85",
        "--prefix-spill-dir", "/tmp/spill", "--prefix-spill-gib", "128"
    };
    auto opt_l3 = parse_serve_cli(9, argv_l3);
    check(opt_l3.ecfg.prefix_kv_pct == 85 && opt_l3.ecfg.prefix_spill_dir == "/tmp/spill" &&
          opt_l3.ecfg.prefix_spill_gib == 128,
          "CLI --prefix-kv-pct and --prefix-spill-dir parsed cleanly");

    bool threw = false;
    try {
        const char* argv_both[] = {
            "nefon-serve", "--model", "/tmp/m",
            "--prefix-ring-file", "/tmp/ring.bin", "--prefix-spill-dir", "/tmp/spill"
        };
        (void)parse_serve_cli(7, argv_both);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "CLI rejects combining --prefix-ring-file and --prefix-spill-dir");
}

void test_min_vram_opt_in_cli() {
    // 1. Default invocation MUST keep min_vram / tier2 / t2_idx_int8 OFF (strictly opt-in!)
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt = parse_serve_cli(3, argv);
        check(!opt.ecfg.min_vram && !opt.ecfg.alloc_tier2_cold_kv && !opt.ecfg.t2_idx_int8 &&
                  opt.ecfg.vram_arena_mib == 24256 && opt.ecfg.tier2_max_tokens == 0 &&
                  opt.ecfg.vram_kv_cap_override == 0 && opt.ecfg.t2_cache_blks == -1,
              "default CLI leaves minimal-VRAM 500K mode strictly disabled");
    }

    // 2. Single --min-vram flag activates the optimized 500K preset
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--min-vram"};
        auto opt = parse_serve_cli(4, argv);
        check(opt.ecfg.min_vram && opt.ecfg.alloc_tier2_cold_kv && opt.ecfg.t2_idx_int8 &&
                  opt.ecfg.tier2_max_tokens == 512000 && opt.ecfg.vram_kv_cap_override == 2048 &&
                  opt.ecfg.t2_cache_blks == 12288,
              "--min-vram activates opt-in 500K minimal-VRAM preset");
    }

    // 3. Explicit per-knob overrides beat --min-vram preset defaults
    {
        const char* argv[] = {
            "nefon-serve", "--model", "/tmp/m", "--min-vram",
            "--t2-idx-fp16", "--t2-cache-blks", "4096", "--tier2-max-tokens", "600000", "--vram-kv-cap", "4096"
        };
        auto opt = parse_serve_cli(11, argv);
        check(opt.ecfg.min_vram && opt.ecfg.alloc_tier2_cold_kv && !opt.ecfg.t2_idx_int8 &&
                  opt.ecfg.t2_cache_blks == 4096 && opt.ecfg.tier2_max_tokens == 600000 &&
                  opt.ecfg.vram_kv_cap_override == 4096,
              "--min-vram respects explicit user overrides (--t2-idx-fp16, --t2-cache-blks, etc.)");
    }

    // 4. --ssd-kv-dir / --ssd-kv-gib (3-tier research names) alias upstream's L3 spillover flags
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--ssd-kv-dir", "/tmp/ssd", "--ssd-kv-gib", "32"};
        auto opt = parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        check(opt.ecfg.prefix_spill_dir == "/tmp/ssd" && opt.ecfg.prefix_spill_gib == 32 && opt.unknown_flags.empty(),
              "CLI --ssd-kv-dir/--ssd-kv-gib alias --prefix-spill-dir/--prefix-spill-gib");
    }

    // 5. --vram-arena-mib keeps BOTH opt.vram_arena_explicit and opt.ecfg.vram_arena_explicit in sync
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--vram-arena-mib", "20480"};
        auto opt = parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        check(opt.ecfg.vram_arena_mib == 20480 && opt.ecfg.vram_arena_explicit && opt.vram_arena_explicit,
              "--vram-arena-mib sets both opt.vram_arena_explicit and opt.ecfg.vram_arena_explicit");
    }
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--vram-arena-mib", "0"};
        bool threw = false;
        try {
            (void)parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "--vram-arena-mib rejects 0");
    }
}

void test_web_ui_telemetry() {
    const auto html = web_ui_html();
    check(html.find("<!DOCTYPE html>") == 0 &&
          html.find("/api/stats") != std::string_view::npos &&
          html.find("/v1/chat/completions") != std::string_view::npos,
          "embedded web UI HTML contains realtime stats and chat endpoints");
    check(html.find("syncSparkCanvasSize") != std::string_view::npos &&
          html.find("ResizeObserver") != std::string_view::npos &&
          html.find("main.mode-stats canvas.spark") != std::string_view::npos,
          "embedded web UI sparklines dynamically resize backing canvas on pane resize");

    LiveTelemetry tel;
    check(tel.active_json()["phase"] == "idle", "telemetry starts idle");
    {
        LiveTelemetry::ActiveGuard g(tel);
        tel.begin_prefill(7, true, 12000);
        auto a1 = tel.active_json();
        check(a1["phase"] == "prefill" && a1["req_id"] == 7 &&
              a1["api"] == "anthropic" && a1["prompt_tokens"] == 12000,
              "telemetry tracks active prefill phase");
        tel.mark_prefill_done(8000, 1);
        tel.add_output_tokens(9);
        auto a2 = tel.active_json();
        check(a2["phase"] == "decode" && a2["prefix_hit"] == 8000 && a2["output_tokens"] == 10,
              "telemetry tracks active decode phase and output tokens");
    }
    check(tel.active_json()["phase"] == "idle", "ActiveGuard resets telemetry to idle");

    const uint64_t total_recs = LiveTelemetry::kMaxHistory + 8;
    for (uint64_t i = 1; i <= total_recs; ++i) {
        LiveTelemetry::RequestRecord r;
        r.id = i;
        r.api = (i % 2 == 0) ? "anthropic" : "openai";
        r.in_tokens = 1000;
        r.prefix_hit = 500;
        r.out_tokens = 101;
        r.prefill_ms = 500.0;
        r.decode_ms = 5000.0;
        r.finish_reason = "stop";
        tel.record_history(std::move(r));
    }
    auto recent = tel.recent_json();
    check(recent.size() == LiveTelemetry::kMaxHistory && recent[0]["id"] == total_recs &&
          recent[0]["decode_tps"] == 20.0 && recent[0]["prefill_tps"] == 1000.0,
          "telemetry history ring buffer caps at kMaxHistory with newest-first rates");

    // web_tools SSRF URL validation, HTML-to-text, and DuckDuckGo HTML parser
    check(web_tools::is_safe_public_http_url("https://example.com/docs?a=1"),
          "web_tools accepts public https URL");
    check(!web_tools::is_safe_public_http_url("file:///etc/passwd"),
          "web_tools rejects file:// scheme");
    check(!web_tools::is_safe_public_http_url("http://127.0.0.1:8902/health"),
          "web_tools blocks loopback IPv4");
    check(!web_tools::is_safe_public_http_url("http://localhost:8080/"),
          "web_tools blocks localhost");
    check(!web_tools::is_safe_public_http_url("http://169.254.169.254/latest/meta-data/"),
          "web_tools blocks cloud metadata link-local IP");
    check(!web_tools::is_safe_public_http_url("http://192.168.1.1/admin"),
          "web_tools blocks RFC1918 private IP");
    check(!web_tools::is_safe_public_http_url("https://user:pass@example.com/"),
          "web_tools blocks embedded credentials");
    check(!web_tools::is_safe_public_http_url("http://2130706433/"),
          "web_tools blocks decimal integer loopback IP");
    check(!web_tools::is_safe_public_http_url("http://0x7f000001/"),
          "web_tools blocks hex loopback IP");
    check(!web_tools::is_safe_public_http_url("http://127.1/"),
          "web_tools blocks shortened loopback IP");
    check(!web_tools::is_safe_public_http_url("http://[::ffff:127.0.0.1]/"),
          "web_tools blocks IPv4-mapped loopback IPv6");
    check(!web_tools::is_safe_public_http_url("http://[::ffff:169.254.169.254]/latest/"),
          "web_tools blocks IPv4-mapped metadata IPv6");
    check(!web_tools::is_safe_public_http_url("http://[0::1]/"),
          "web_tools blocks non-canonical IPv6 loopback");
    check(!web_tools::is_safe_public_http_url("http://[fe90::1]/"),
          "web_tools blocks fe80::/10 link-local IPv6");
    check(!web_tools::is_safe_public_http_url("https://example.com./"),
          "web_tools rejects trailing-dot FQDN to keep CURLOPT_RESOLVE exact");

    std::string readable = web_tools::html_to_readable_text(
        "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
        "<body><h1>Hello &amp; Welcome</h1><p>Line 1 &lt;ok&gt;.</p></body></html>", 1000);
    check(readable.find("Hello & Welcome") != std::string::npos &&
          readable.find("Line 1 <ok>.") != std::string::npos &&
          readable.find("alert(1)") == std::string::npos &&
          readable.find("color:red") == std::string::npos,
          "web_tools strips script/style and decodes entities");

    std::string main_page =
        "<html><head><title>NVDA Quote</title></head><body>"
        "<nav>Home News Finance Sports Fantasy Football Solitaire</nav>"
        "<main><h1>NVIDIA Corporation (NVDA)</h1><p>Price: 128.29 (+0.59%) Previous Close 125.57 Open 125.33 Day Range 123.88 - 129.00 Volume 42M</p></main>"
        "<footer>Copyright 2026</footer></body></html>";
    std::string main_txt = web_tools::html_to_readable_text(main_page, 1000);
    check(main_txt.find("Title: NVDA Quote") != std::string::npos &&
          main_txt.find("Price: 128.29") != std::string::npos &&
          main_txt.find("Solitaire") == std::string::npos &&
          main_txt.find("Copyright 2026") == std::string::npos,
          "web_tools extracts <main> landmark + title and strips nav/footer boilerplate");

    const std::string ddg_sample =
        "<a class=\"result__a\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpage&amp;rut=1\">Example Page</a>"
        "<a class=\"result__snippet\">A &quot;clean&quot; summary snippet.</a>";
    auto ddg = web_tools::parse_ddg_html_results(ddg_sample, 5);
    check(ddg.size() == 1 && ddg[0]["title"] == "Example Page" &&
          ddg[0]["url"] == "https://example.org/page" &&
          ddg[0]["snippet"] == "A \"clean\" summary snippet.",
          "web_tools parses DuckDuckGo result title, unwrapped URL, and snippet");

    // CLI --web-tools / --no-web-tools / --web-search / --no-web-search / --device flags
    {
        const char* argv_def[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt_def = parse_serve_cli(3, argv_def);
        check(!opt_def.scfg.web_fetch_enabled && !opt_def.scfg.web_search_enabled,
              "CLI web_fetch and web_search default to opt-in (false)");
        const char* argv_wt[] = {"nefon-serve", "--model", "/tmp/m", "--web-tools", "--device", "2"};
        auto opt_wt = parse_serve_cli(6, argv_wt);
        check(opt_wt.scfg.web_fetch_enabled && opt_wt.scfg.web_search_enabled &&
              opt_wt.scfg.device_id == 2 && opt_wt.ecfg.device_id == 2 && opt_wt.unknown_flags.empty(),
              "CLI --web-tools enables both fetch & search and --device propagates to scfg");
        const char* argv_nos[] = {"nefon-serve", "--model", "/tmp/m", "--web-tools", "--no-web-search"};
        auto opt_nos = parse_serve_cli(5, argv_nos);
        check(opt_nos.scfg.web_fetch_enabled && !opt_nos.scfg.web_search_enabled && opt_nos.unknown_flags.empty(),
              "CLI --web-tools --no-web-search keeps web_fetch on and disables web_search");
        const char* argv_off[] = {"nefon-serve", "--model", "/tmp/m", "--web-tools", "--no-web-tools"};
        auto opt_off = parse_serve_cli(5, argv_off);
        check(!opt_off.scfg.web_fetch_enabled && !opt_off.scfg.web_search_enabled && opt_off.unknown_flags.empty(),
              "CLI --no-web-tools disables both fetch and search");
    }
}

void test_lora_cli() {
    {
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m"};
        auto opt = parse_serve_cli(3, argv);
        check(opt.ecfg.lora_dir.empty() && opt.ecfg.lora_scale == 1.0f && opt.unknown_flags.empty(),
              "CLI LoRA defaults: empty lora_dir and lora_scale 1.0");
    }
    const float valid_scales[] = {0.0f, 1.0f, 2.5f, 8.0f};
    for (float expected : valid_scales) {
        const std::string scale_str = std::to_string(expected);
        const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--lora", "/tmp/adapter",
                              "--lora-scale", scale_str.c_str()};
        auto opt = parse_serve_cli(7, argv);
        check(opt.ecfg.lora_dir == "/tmp/adapter" && opt.ecfg.lora_scale == expected &&
              opt.unknown_flags.empty(),
              ("CLI --lora <dir> and --lora-scale " + scale_str + " parsed cleanly").c_str());
    }
    const char* invalid_scales[] = {"-0.1", "8.1", "nan", "inf", "abc", ""};
    for (const char* bad : invalid_scales) {
        bool threw = false;
        try {
            const char* argv[] = {"nefon-serve", "--model", "/tmp/m", "--lora-scale", bad};
            (void)parse_serve_cli(5, argv);
        } catch (const std::exception&) {
            threw = true;
        }
        const std::string msg = std::string("CLI --lora-scale rejects invalid value '") + bad + "'";
        check(threw, msg.c_str());
    }
}

void test_moe_cache_health_json() {
    {
        nlohmann::json j = {{"status", "ok"}};
        MoeCacheHealthInfo off{};
        append_moe_cache_health_json(j, off);
        check(j.contains("moe_cache_enabled") && j["moe_cache_enabled"] == false,
              "/health default moe_cache_enabled is false");
        check(j.contains("moe_cache_zero_copy") && j["moe_cache_zero_copy"] == false,
              "/health default moe_cache_zero_copy is false");
        check(j.contains("moe_cache_slots") && j["moe_cache_slots"] == 0,
              "/health default moe_cache_slots is 0");
        check(j.contains("moe_cache_vram_mib") && j["moe_cache_vram_mib"].get<double>() == 0.0,
              "/health default moe_cache_vram_mib is 0.0");
        check(j.contains("moe_cache_hit_rate") && j["moe_cache_hit_rate"].get<double>() == 0.0,
              "/health default moe_cache_hit_rate is 0.0");
        check(j.contains("moe_cache_h2d_mib_per_tok") && j["moe_cache_h2d_mib_per_tok"].get<double>() == 0.0,
              "/health default moe_cache_h2d_mib_per_tok is 0.0");
    }
    {
        nlohmann::json j = {{"status", "ok"}};
        MoeCacheHealthInfo on{};
        on.enabled = true;
        on.zero_copy = true;
        on.slots = 2730;
        on.vram_mib = 4095.0;
        on.total_hits = 850;
        on.total_misses = 150;
        on.total_fill_bytes = 200ULL * (1ULL << 20);  // 200 MiB
        on.total_tokens = 100;
        append_moe_cache_health_json(j, on);
        check(j["moe_cache_enabled"] == true && j["moe_cache_zero_copy"] == true &&
              j["moe_cache_slots"] == 2730,
              "/health active moe_cache enabled/zero_copy/slots reported");
        check(std::abs(j["moe_cache_vram_mib"].get<double>() - 4095.0) < 0.2,
              "/health active moe_cache_vram_mib reported");
        check(std::abs(j["moe_cache_hit_rate"].get<double>() - 0.85) < 1e-4,
              "/health active moe_cache_hit_rate == 0.85");
        check(std::abs(j["moe_cache_h2d_mib_per_tok"].get<double>() - 2.0) < 1e-3,
              "/health active moe_cache_h2d_mib_per_tok == 2.0");
    }
}
} // namespace

int main() {
    std::printf("== server helpers ==\n");
    test_p0_2_empty_tools_gating();
    test_p0_1_tool_choice();
    test_p1_2_openai_usage_cached();
    test_p1_3_photon_threshold_cli();
    test_p1_5_models_context_length();
    test_p2_1_default_max_tokens_cli();
    test_p2_3_anthropic_parity();
    test_mmap_memory_cli();
    test_p2_4_sse_keep_alive();
    test_stream_parser_hardening();
    test_parallel_tool_cap_and_helpers();
    test_session_guest_policy();
    test_adaptive_spec_controller();
    test_photon_dsa_and_prefill_cli();
    test_multimodal_cli_and_anthropic_blocks();
    test_min_vram_opt_in_cli();
    test_web_ui_telemetry();
    test_lora_cli();
    test_moe_cache_health_json();
    {
        const char* av1[] = {"nefon-serve", "--model", "m"};
        auto o1 = parse_serve_cli(3, const_cast<char**>(av1));
        check(o1.enable_dflash2 == true, "CLI enable_dflash2 defaults to true");
        const char* av2[] = {"nefon-serve", "--model", "m", "--no-dflash2", "--mtp1-model", "/tmp/mtp1.gguf"};
        auto o2 = parse_serve_cli(6, const_cast<char**>(av2));
        check(o2.enable_dflash2 == false && o2.mtp1_model_path == "/tmp/mtp1.gguf",
              "CLI --no-dflash2 and --mtp1-model parsed cleanly");
    }
    {
        NgramDraftMatcher m;
        std::vector<int64_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 999, 10, 20, 30};
        m.seed_prompt(prompt.data(), prompt.size());
        int64_t blk[8] = {};
        check(m.try_match_fastpath(40, 8, blk, 8), "NgramDraftMatcher fastpath matches 4-gram");
        check(blk[0] == 40 && blk[1] == 50 && blk[7] == 110, "NgramDraftMatcher fills exact continuation");
        m.note_fastpath_result(1);
        check(!m.try_match_fastpath(40, 8, blk, 8), "NgramDraftMatcher cools down after k_acc=1 miss");
        int64_t sblk[6] = {30, 40, -1, -1, -1, -1};
        NgramDraftMatcher m2;
        std::vector<int64_t> p2 = {10, 20, 30, 40, 50, 60, 70, 80, 999, 10, 20};
        m2.seed_prompt(p2.data(), p2.size());
        check(m2.try_splice_tail(30, 6, sblk, 4) && sblk[2] == 50 && sblk[5] == 80,
              "NgramDraftMatcher splices tail when 3-gram + d1 match");
    }
    {
        ServeCliOptions p_low;
        p_low.preset = "auto";
        apply_serve_preset(p_low, /*detected_vram_gib=*/16.0);
        check(p_low.ecfg.kv_cache_mode == "kvarn-k4v4" && p_low.scfg.max_context_override == 131072,
              "CLI --preset auto on 16GB selects low-vram defaults");

        ServeCliOptions p_lc;
        p_lc.preset = "long-context";
        apply_serve_preset(p_lc, 24.0);
        check(p_lc.ecfg.kv_cache_mode == "kvarn-k4v4" && p_lc.prefill_profile == "photon-dsa" &&
                  p_lc.scfg.max_context_override == 524288,
              "CLI --preset long-context selects kvarn-k4v4 + 512K");

        ServeCliOptions cfg_opt;
        const json cfg = json::parse(R"({"model":"/tmp/m","alias":"my-model","port":9001,"preset":"balanced"})");
        apply_serve_config_json(cfg, cfg_opt);
        apply_serve_preset(cfg_opt, 24.0);
        check(cfg_opt.model_dir == "/tmp/m" && cfg_opt.scfg.model_id == "my-model" &&
                  cfg_opt.scfg.port == 9001 && cfg_opt.ecfg.kv_cache_mode == "int8",
              "apply_serve_config_json + balanced preset populates ServeCliOptions");
    }
    {
        const char* argv[] = {"nefon-serve", "--doctor", "--list-models", "--dry-run", "--inspect-model",
                              "--init-config", "--interactive", "--install-service",
                              "--save-preset", "/tmp/p.json", "--persist-cache", "--model", "/tmp/m"};
        const ServeCliOptions cli = parse_serve_cli(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        check(cli.run_doctor && cli.list_models && cli.dry_run && cli.inspect_model &&
                  cli.init_config && cli.interactive && cli.install_service &&
                  cli.save_preset_path == "/tmp/p.json" && cli.ecfg.session_resume &&
                  cli.model_dir == "/tmp/m",
              "CLI UX/ops flags parse together cleanly");

        const MemorySplitPlan split = plan_auto_memory_split(
            /*weight_gib=*/80.0, /*companion_gib=*/2.0,
            /*vram_free_gib=*/22.0, /*ram_avail_gib=*/96.0, /*disk_free_gib=*/200.0,
            /*req_ctx=*/131072, /*explicit_kv=*/"", "/tmp/spill");
        check(split.fits_with_offload && split.vram_arena_mib > 0 && split.moe_ram_gib > 0 &&
                  split.kv_cache_mode == "kvarn-k4v4",
              "plan_auto_memory_split enables MoE RAM + 4-bit KV offload for 80GiB model on 22GiB VRAM");

        ServeCliOptions split_opt;
        split_opt.model_dir = "/tmp/m";
        apply_memory_split_plan(split, split_opt);
        const std::string preset_txt = format_memory_split_preset_json(split_opt, split);
        const json pj = json::parse(preset_txt);
        ServeCliOptions roundtrip;
        apply_serve_config_json(pj, roundtrip);
        check(roundtrip.ecfg.vram_arena_mib == split_opt.ecfg.vram_arena_mib &&
                  roundtrip.ecfg.moe_ram_gib == split_opt.ecfg.moe_ram_gib &&
                  roundtrip.ecfg.prefix_ring_gib == split_opt.ecfg.prefix_ring_gib,
              "format_memory_split_preset_json roundtrips through apply_serve_config_json");

        const std::string init_txt = format_init_config_json("/tmp/m", "alias-m", 8902, "auto", "");
        const json ij = json::parse(init_txt);
        check(ij["model"] == "/tmp/m" && ij["alias"] == "alias-m" && ij["port"] == 8902,
              "format_init_config_json produces valid JSON");
    }
    {
        check(classify_prefix_miss_reason(0, 0, 0, false, false, false) == "cold_empty",
              "classify_prefix_miss_reason reports cold_empty");
        check(classify_prefix_miss_reason(1024, 1024, 1024, false, false, false) == "hit",
              "classify_prefix_miss_reason reports hit");
        check(classify_prefix_miss_reason(4096, 2048, 512, true, false, false) == "hit_swa_clamped",
              "classify_prefix_miss_reason reports hit_swa_clamped when clamped with hit > 0");
        check(classify_prefix_miss_reason(4096, 2048, 0, false, false, true) == "swa_window_miss",
              "classify_prefix_miss_reason reports swa_window_miss when reuse fails");
        check(classify_prefix_miss_reason(2048, 128, 0, false, true, false) == "photon_min_tokens",
              "classify_prefix_miss_reason reports photon_min_tokens");
        check(classify_prefix_miss_reason(2048, 37, 0, false, false, false) == "mismatch_at_37",
              "classify_prefix_miss_reason reports mismatch_at_<pos>");
        check(classify_prefix_miss_reason(2048, 0, 0, false, false, false, true) == "session_switched",
              "classify_prefix_miss_reason reports session_switched");
        check(classify_prefix_miss_reason(2943, 132000, 131968, false, false, false, false, true) == "hit_host_restore",
              "classify_prefix_miss_reason reports hit_host_restore");
        check(classify_prefix_miss_reason(2943, 132000, 131072, true, false, false, false, true) == "hit_host_swa_clamped",
              "classify_prefix_miss_reason reports hit_host_swa_clamped");

        // Host-RAM prefix snapshot cache policy helpers
        {
            std::vector<int64_t> a(2000), b(2500), c(2000);
            for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<int64_t>(i + 1);
            for (size_t i = 0; i < b.size(); ++i) b[i] = (i < 1800) ? static_cast<int64_t>(i + 1) : static_cast<int64_t>(90000 + i);
            for (size_t i = 0; i < c.size(); ++i) c[i] = (i < 400) ? static_cast<int64_t>(i + 1) : static_cast<int64_t>(50000 + i);

            check(compute_token_lcp(a, b) == 1800, "compute_token_lcp finds exact prefix length");
            check(compute_token_lcp(a, c) == 400, "compute_token_lcp stops at first mismatch");

            std::vector<const std::vector<int64_t>*> existing = {&c, &a};
            check(find_superseded_host_prefix(existing, b, 512) == 1,
                  "find_superseded_host_prefix deduplicates >=75% overlapping thread");
            std::vector<int64_t> unrelated(2000, 777);
            check(find_superseded_host_prefix(existing, unrelated, 512) == static_cast<size_t>(-1),
                  "find_superseded_host_prefix returns npos for unrelated thread");

            // Weighted LRU: a 132K main thread (seq=1) must beat a newer 3K side prompt (seq=5)
            std::vector<HostPrefixMeta> metas_mixed = {
                {1, /*last_use_seq=*/1, /*cur_pos=*/132000, 700ULL << 20},
                {2, /*last_use_seq=*/5, /*cur_pos=*/2943,    40ULL << 20},
                {3, /*last_use_seq=*/6, /*cur_pos=*/6184,    55ULL << 20},
            };
            check(select_host_prefix_eviction_victim(metas_mixed) == 1,
                  "select_host_prefix_eviction_victim evicts short side prompt before 132K main thread");

            // Between two long (>=16K) threads, pure LRU wins
            std::vector<HostPrefixMeta> metas_long = {
                {10, /*last_use_seq=*/2, /*cur_pos=*/132000, 700ULL << 20},
                {11, /*last_use_seq=*/4, /*cur_pos=*/88532,  480ULL << 20},
            };
            check(select_host_prefix_eviction_victim(metas_long) == 0,
                  "select_host_prefix_eviction_victim uses pure LRU between two long threads");
        }

        // Fixed-frame media-omission suffix-alignment reuse tests
        {
            constexpr int kVocab = 200000;
            std::vector<int64_t> hist;
            hist.reserve(12000);
            for (int i = 0; i < 3000; ++i) hist.push_back((i * 31 + 7) % 50000);
            const size_t img_stub_pos = hist.size();
            for (int i = 0; i < 18; ++i) hist.push_back(60000 + i); // tool close + synthetic user hdr
            for (int i = 0; i < 729; ++i) hist.push_back(-1000000LL - i); // synthetic visual patch IDs
            for (int i = 0; i < 5; ++i) hist.push_back(70000 + i); // image_end + eot
            const size_t after_img = hist.size();
            for (int i = 0; i < 6000; ++i) hist.push_back((i * 17 + 12345) % 80000);
            const size_t ck_raw = hist.size();
            for (int i = 0; i < 140; ++i) hist.push_back(90000 + i); // stripped <|thought|> tail

            // Case 1: OMP replaces image with 10-token `[1 image omitted: provider]`, strips thought, appends 800 new tok
            std::vector<int64_t> prompt;
            prompt.insert(prompt.end(), hist.begin(), hist.begin() + static_cast<ptrdiff_t>(img_stub_pos));
            for (int i = 0; i < 10; ++i) prompt.push_back(85000 + i); // omitted stub
            prompt.insert(prompt.end(), hist.begin() + static_cast<ptrdiff_t>(after_img),
                          hist.begin() + static_cast<ptrdiff_t>(ck_raw));
            const size_t expected_prompt_end = prompt.size();
            for (int i = 0; i < 800; ++i) prompt.push_back(110000 + i); // new turn + new image
            const size_t raw_lcp = compute_token_lcp(hist, prompt);
            check(raw_lcp == img_stub_pos, "media-omit test LCP stops at omitted image");
            const auto al = find_media_omission_suffix_alignment(hist, prompt, raw_lcp, kVocab, ck_raw);
            check(al.matched && al.hist_end == ck_raw && al.prompt_end == expected_prompt_end &&
                      al.delta == static_cast<int64_t>(expected_prompt_end) - static_cast<int64_t>(ck_raw),
                  "find_media_omission_suffix_alignment matches omitted image with stripped thought tail");

            // Case 2: Text edit inside recent 4096-token tail must be rejected
            auto prompt_recent_edit = prompt;
            prompt_recent_edit[expected_prompt_end - 1000] ^= 12345;
            const auto al_re = find_media_omission_suffix_alignment(hist, prompt_recent_edit, raw_lcp, kVocab, ck_raw);
            check(!al_re.matched, "find_media_omission_suffix_alignment rejects edits inside recent 4K tail");

            // Case 3: Plain text edit (no visual token IDs in hist at raw_lcp) must be rejected
            auto hist_text = hist;
            for (size_t i = img_stub_pos; i < after_img; ++i) hist_text[i] = 42000 + static_cast<int64_t>(i - img_stub_pos);
            const auto al_txt = find_media_omission_suffix_alignment(hist_text, prompt, raw_lcp, kVocab, ck_raw);
            check(!al_txt.matched, "find_media_omission_suffix_alignment rejects non-visual text deletions");

            // Case 4: Visual omission too close to the end (< 4096 tokens remaining) must be rejected
            std::vector<int64_t> hist_near(hist.begin(), hist.begin() + static_cast<ptrdiff_t>(img_stub_pos + 2000));
            std::vector<int64_t> prompt_near(prompt.begin(), prompt.begin() + static_cast<ptrdiff_t>(img_stub_pos + 1300));
            const auto al_near = find_media_omission_suffix_alignment(hist_near, prompt_near, raw_lcp, kVocab, 0);
            check(!al_near.matched, "find_media_omission_suffix_alignment rejects omissions inside recent 4K SWA guard");
        }

        const char* av[] = {"nefon-serve", "--model", "m", "--think-budget-ratio", "0.65", "--log-prefix-diff"};
        auto o = parse_serve_cli(6, const_cast<char**>(av));
        check(o.log_prefix_diff && o.scfg.think_budget_ratio > 0.64f && o.scfg.think_budget_ratio < 0.66f,
              "CLI --think-budget-ratio and --log-prefix-diff parsed cleanly");

        const char* av_lf[] = {"nefon-serve", "--model", "m", "--log-format", "json"};
        auto o_lf = parse_serve_cli(5, const_cast<char**>(av_lf));
        check(o_lf.log_format == "json", "CLI --log-format json parsed cleanly");

        http_common::LogRingBuffer ring(2);
        ring.push("req", {{"id", 1}});
        ring.push("req", {{"id", 2}});
        ring.push("req", {{"id", 3}});
        const auto snap = ring.snapshot();
        check(snap.size() == 2 && snap[0]["id"] == 2 && snap[1]["id"] == 3,
              "LogRingBuffer caps entries and preserves newest order");

        const char* av_pc[] = {"nefon-serve", "--model", "m", "--idle-exit-s", "300", "--max-queue", "4"};
        auto o_pc = parse_serve_cli(7, const_cast<char**>(av_pc));
        check(o_pc.scfg.idle_exit_s == 300 && o_pc.scfg.max_queue == 4,
              "CLI --idle-exit-s and --max-queue parsed cleanly");

        // Generalized periodic token-loop detector (periods 1..16)
        {
            check(!has_token_repeat_loop({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
                  "has_token_repeat_loop ignores non-repeating tokens");
            check(!has_token_repeat_loop(std::vector<int64_t>(63, 42)),
                  "has_token_repeat_loop requires >=64 tokens for period-1");
            check(has_token_repeat_loop(std::vector<int64_t>(64, 42)),
                  "has_token_repeat_loop detects period-1 at 64 tokens");
            std::vector<int64_t> p2 = {9, 10, 11};
            for (int i = 0; i < 31; ++i) { p2.push_back(1); p2.push_back(2); }
            check(!has_token_repeat_loop(p2),
                  "has_token_repeat_loop ignores 31 cycles of period-2 (62 tok)");
            p2.push_back(1); p2.push_back(2);
            check(has_token_repeat_loop(p2),
                  "has_token_repeat_loop detects period-2 at 64 tokens (32 cycles)");
            // Regression: valid code tuples like `(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)` (period-5 x 6 = 30 tok)
            // and 16-element float arrays (period-5 x 16 = 80 tok) must NEVER false-trigger.
            std::vector<int64_t> p5_code = {99, 98};
            for (int i = 0; i < 16; ++i) {
                for (int64_t t : {28, 26, 28, 24, 220}) p5_code.push_back(t);
            }
            check(!has_token_repeat_loop(p5_code),
                  "has_token_repeat_loop ignores 16-element 0.0 array literal (period-5 x 16 = 80 tok)");
            // Period-3: ['\n', '\n', '.'] x 32 = 96 tokens MUST trigger
            std::vector<int64_t> p3 = {99, 98};
            for (int i = 0; i < 32; ++i) { p3.push_back(10); p3.push_back(10); p3.push_back(46); }
            check(has_token_repeat_loop(p3),
                  "has_token_repeat_loop detects period-3 loop at 96 tokens");
            // Period-6 phrase repeated 15 times (90 tok) must NOT trigger; 16 times (96 tok) MUST trigger
            std::vector<int64_t> p6 = {500, 501};
            for (int i = 0; i < 15; ++i) {
                for (int64_t t : {101, 102, 103, 104, 105, 106}) p6.push_back(t);
            }
            check(!has_token_repeat_loop(p6),
                  "has_token_repeat_loop ignores 15 cycles of period-6 (90 tok)");
            for (int64_t t : {101, 102, 103, 104, 105, 106}) p6.push_back(t);
            check(has_token_repeat_loop(p6),
                  "has_token_repeat_loop detects 16 cycles of period-6 (96 tok)");
            // Period-16 repeated 7 times (112 tok) must NOT trigger; 8 times (128 tok) MUST trigger
            std::vector<int64_t> p16 = {777};
            for (int i = 0; i < 7; ++i) {
                for (int64_t t = 1; t <= 16; ++t) p16.push_back(t);
            }
            check(!has_token_repeat_loop(p16),
                  "has_token_repeat_loop ignores 7 cycles of period-16 (112 tok)");
            for (int64_t t = 1; t <= 16; ++t) p16.push_back(t);
            check(has_token_repeat_loop(p16),
                  "has_token_repeat_loop detects 8 cycles of period-16 (128 tok)");
            // int32_t overload (Inkling-2 / 32-bit token vectors)
            std::vector<int32_t> p3_i32 = {99, 98};
            for (int i = 0; i < 32; ++i) { p3_i32.push_back(10); p3_i32.push_back(10); p3_i32.push_back(46); }
            check(has_token_repeat_loop(p3_i32),
                  "has_token_repeat_loop(int32_t) detects period-3 loop");
            check(!has_token_repeat_loop(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
                  "has_token_repeat_loop(int32_t) ignores non-repeating tokens");
        }

        // ContextScaleStats medians + per-bucket scalability metrics
        {
            LiveTelemetry lt;
            // 3 requests in 0-4K bucket: decode_tps = 100, 150, 200 (p50 = 150); new_pre = 1000, 500, 100
            lt.record_history({1, 1000, "openai", 1000, 0,    100, 1000.0, 1000.0, 10, 20, "stop", true});
            lt.record_history({2, 2000, "openai", 2000, 1500, 150,  500.0, 1000.0, 10, 25, "stop", true});
            lt.record_history({3, 3000, "openai", 3000, 2900, 200,  200.0, 1000.0, 10, 30, "stop", true});
            // 2 requests in 64K-128K bucket: decode_tps = 120, 180 (p50 = 150); new_pre = 64000 (cold 1000/s), 320 (warm 800/s)
            lt.record_history({4, 4000, "openai", 90000, 26000, 120, 64000.0, 1000.0, 10, 20, "stop", true});
            lt.record_history({5, 5000, "openai", 95000, 94680, 180,   400.0, 1000.0, 10, 30, "stop", true});

            const auto med = lt.medians_json();
            check(med["reqs"] == 5, "LiveTelemetry medians counts all 5 requests");
            check(std::fabs(med["decode_tps_p50"].get<double>() - 150.0) < 0.2,
                  "LiveTelemetry global decode_tps_p50 == 150.0");
            check(std::fabs(med["prefill_tps_256plus_p50"].get<double>() - 1000.0) < 0.2,
                  "LiveTelemetry prefill_tps_256plus_p50 filters <256-tok warm suffixes");

            const auto cbks = lt.context_buckets_json();
            check(cbks.size() == 2, "LiveTelemetry emits 2 populated context buckets");
            check(cbks[0]["bucket"] == "0-4K" && cbks[0]["reqs"] == 3,
                  "bucket 0 is 0-4K with 3 reqs");
            check(std::fabs(cbks[0]["decode_tps_p50"].get<double>() - 150.0) < 0.2,
                  "0-4K bucket decode_tps_p50 == 150.0");
            check(cbks[1]["bucket"] == "64K-128K" && cbks[1]["reqs"] == 2,
                  "bucket 1 is 64K-128K with 2 reqs");
            check(std::fabs(cbks[1]["decode_tps_p50"].get<double>() - 150.0) < 0.2,
                  "64K-128K bucket decode_tps_p50 == 150.0");
            check(std::fabs(cbks[1]["prefill_tps_p50"].get<double>() - 900.0) < 0.2,
                  "64K-128K bucket prefill_tps_p50 == 900.0");
            check(ContextScaleStats::bucket_index(1048576) == ContextScaleStats::kNumBuckets - 1,
                  "1M+ context maps to final bucket");

            // Issue #29: LiveTelemetry TPOT p50/p99 ring buffer & wraparound
            LiveTelemetry tpot_lt;
            check(tpot_lt.tpot_sample_count() == 0 && tpot_lt.tpot_p50_ms() == 0.0 && tpot_lt.tpot_p99_ms() == 0.0,
                  "LiveTelemetry TPOT empty state returns 0.0");
            for (int i = 1; i <= 100; ++i) {
                tpot_lt.record_tpot_ms(static_cast<double>(i));
            }
            check(tpot_lt.tpot_sample_count() == 100, "LiveTelemetry TPOT records 100 samples");
            check(std::fabs(tpot_lt.tpot_p50_ms() - 50.5) < 0.05, "LiveTelemetry TPOT p50 == 50.5 ms");
            check(std::fabs(tpot_lt.tpot_p99_ms() - 99.01) < 0.05, "LiveTelemetry TPOT p99 == 99.01 ms");
            // Burst recording splits total burst ms across count tokens
            tpot_lt.record_tpot_ms(20.0, 4);
            check(tpot_lt.tpot_sample_count() == 104, "LiveTelemetry TPOT burst records count samples");
            // Ring buffer wraparound caps size at 4096 and retains latest values
            for (int i = 0; i < 4200; ++i) {
                tpot_lt.record_tpot_ms(6.25);
            }
            check(tpot_lt.tpot_sample_count() == 4096, "LiveTelemetry TPOT ring caps at 4096 samples");
            check(std::fabs(tpot_lt.tpot_p50_ms() - 6.25) < 1e-6 &&
                  std::fabs(tpot_lt.tpot_p99_ms() - 6.25) < 1e-6,
                  "LiveTelemetry TPOT ring wraparound overwrites stale entries");

            // Speculative burst coalescing: 15 ms step emitting 3 tokens (15.0, 0.007, 0.006 ms)
            // amortizes to ~5.004 ms/tok instead of polluting p50 with 0.007 ms loop ticks!
            LiveTelemetry burst_lt;
            burst_lt.record_tpot_interval_ms(15.0, 1);
            burst_lt.record_tpot_interval_ms(0.007, 1);
            burst_lt.record_tpot_interval_ms(0.006, 1);
            burst_lt.record_tpot_interval_ms(12.0, 1);
            burst_lt.record_tpot_interval_ms(0.005, 1);
            burst_lt.flush_pending_tpot_burst();
            check(burst_lt.tpot_sample_count() == 5, "LiveTelemetry burst coalescing preserves total token count");
            check(std::fabs(burst_lt.tpot_p50_ms() - 5.00433) < 0.01 &&
                  std::fabs(burst_lt.tpot_p99_ms() - 6.0025) < 0.01,
                  "LiveTelemetry burst coalescing amortizes speculative steps cleanly");
        }

        // Offline --eval-logits CLI parsing & validation (Issue #38)
        {
            const char* argv_ok[] = {
                "nefon-serve", "--model", "/tmp/m",
                "--eval-logits", "/tmp/p.jsonl", "--out", "/tmp/out.bin",
                "--eval-logits-topk", "0", "--eval-ppl"
            };
            const auto o = parse_serve_cli(10, argv_ok);
            check(o.eval_logits_path == "/tmp/p.jsonl" && o.eval_logits_out == "/tmp/out.bin" &&
                  o.eval_logits_topk == 0 && o.eval_ppl,
                  "CLI --eval-logits/--out/--eval-logits-topk/--eval-ppl parsed cleanly");

            bool threw_no_out = false;
            try {
                const char* argv_bad[] = {"nefon-serve", "--model", "/tmp/m", "--eval-logits", "/tmp/p.jsonl"};
                (void)parse_serve_cli(5, argv_bad);
            } catch (const std::invalid_argument&) {
                threw_no_out = true;
            }
            check(threw_no_out, "CLI --eval-logits without --out throws invalid_argument");

            bool threw_neg_k = false;
            try {
                const char* argv_badk[] = {
                    "nefon-serve", "--model", "/tmp/m",
                    "--eval-logits", "/tmp/p.jsonl", "--out", "/tmp/o.bin",
                    "--eval-logits-topk", "-1"
                };
                (void)parse_serve_cli(9, argv_badk);
            } catch (const std::invalid_argument&) {
                threw_neg_k = true;
            }
            check(threw_neg_k, "CLI --eval-logits-topk < 0 throws invalid_argument");
        }
    }
    std::printf("== server helpers: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
