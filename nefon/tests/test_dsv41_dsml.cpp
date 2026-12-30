// CPU unit test for DeepSeek-V4.1 DSML parser (non-streaming and incremental streaming).
#include "dsv41_dsml.hpp"
#include "dsv41_dsml_drafter.hpp"
#include <cstdio>
#include <string>
#include <vector>

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const char* msg) {
    if (ok) { ++g_pass; std::printf("  [ok]   %s\n", msg); }
    else    { ++g_fail; std::printf("  [FAIL] %s\n", msg); }
}
} // namespace

int main() {
    using namespace hf::dsv41;

    // 1. Single call with thinking + string/non-string params
    const std::string s1 =
        "Let me check weather.</think>Sure!\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Hà Nội</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"meta\" string=\"false\">{\"unit\": \"c\", \"arr\": [1, true]}</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    auto p1 = parse_dsv41_completion(s1, true, "c_");
    check(p1.reasoning == "Let me check weather.", "single call reasoning extracted");
    check(p1.content == "Sure!", "single call preamble content preserved");
    check(p1.tool_calls.size() == 1 && p1.tool_calls[0].name == "get_weather", "single call name parsed");
    auto j1 = nlohmann::json::parse(p1.tool_calls[0].arguments_json);
    check(j1["city"] == "Hà Nội" && j1["days"] == 3 && j1["meta"]["unit"] == "c" && j1["meta"]["arr"][1] == true,
          "single call UTF-8 string + int + nested JSON parsed");

    // 2. Parallel calls + namespace::name + zero-arg call
    const std::string s2 =
        "plan</think>\n\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"math::add\">\n"
        "<｜DSML｜ parameter name=\"a\" string=\"false\">7</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "<｜DSML｜ invoke name=\"get_time\">\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    auto p2 = parse_dsv41_completion(s2, true, "p_");
    check(p2.content.empty() && p2.tool_calls.size() == 2, "parallel calls count=2, empty content");
    check(p2.tool_calls[0].name == "math::add" && p2.tool_calls[0].id == "p_0", "parallel[0] namespace::name + id");
    check(p2.tool_calls[1].name == "get_time" && p2.tool_calls[1].arguments_json == "{}", "parallel[1] zero-arg call");

    // 3. Streaming chunk-by-chunk parity (chunk sizes 1, 2, 5, 13 bytes — splits multi-byte UTF-8 and tags!)
    for (size_t csz : {size_t(1), size_t(2), size_t(5), size_t(13)}) {
        DsmlStreamParser sp(true, "c_");
        std::string r_acc, c_acc;
        std::vector<DsmlParsedCall> tcs;
        for (size_t i = 0; i < s1.size(); i += csz) {
            auto ev = sp.feed(s1.substr(i, csz));
            r_acc += ev.reasoning_delta;
            c_acc += ev.content_delta;
            // Verify emitted content delta is valid JSON-dumpable UTF-8 at every chunk!
            nlohmann::json test_j = {{"r", ev.reasoning_delta}, {"c", ev.content_delta}};
            (void)test_j.dump();
            tcs.insert(tcs.end(), ev.tool_calls.begin(), ev.tool_calls.end());
        }
        auto fin = sp.finish();
        r_acc += fin.reasoning_delta;
        c_acc += fin.content_delta;
        tcs.insert(tcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
        std::string lbl = "streaming parity chunk_size=" + std::to_string(csz);
        check(r_acc == p1.reasoning && c_acc == p1.content && tcs.size() == 1 &&
              tcs[0].name == p1.tool_calls[0].name && tcs[0].arguments_json == p1.tool_calls[0].arguments_json,
              lbl.c_str());
    }

    // 4. Truncated/malformed DSML falls back cleanly to content
    const std::string s4 = "Hello\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"broken\">";
    auto p4 = parse_dsv41_completion(s4, false);
    check(p4.tool_calls.empty() && p4.content == s4, "truncated DSML falls back cleanly to content");

    // 5. Truncated thinking (no </think>) keeps text in reasoning
    auto p5 = parse_dsv41_completion("still thinking...", true);
    check(p5.reasoning == "still thinking..." && p5.content.empty(), "truncated thinking preserved in reasoning");

    // 6. C05: Incremental streaming tool_deltas parity + live emission BEFORE </｜DSML｜ calls> + calls_closed signal
    {
        const std::string s_esc =
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"str_replace\">\n"
            "<｜DSML｜ parameter name=\"path\" string=\"true\">src/main.ts</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"old_str\" string=\"true\">const x = \"hello\\nworld\";</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"line\" string=\"false\">42</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"get_time\">\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>";
        for (size_t csz : {size_t(1), size_t(3), size_t(7)}) {
            DsmlStreamParser sp(false, "t_");
            std::vector<std::string> names, ids, args;
            bool saw_start_before_close = false;
            bool saw_calls_closed = false;
            for (size_t i = 0; i < s_esc.size(); i += csz) {
                auto ev = sp.feed(s_esc.substr(i, csz));
                for (const auto& d : ev.tool_deltas) {
                    if (d.is_start) {
                        if (static_cast<int>(names.size()) <= d.index) {
                            names.resize(d.index + 1);
                            ids.resize(d.index + 1);
                            args.resize(d.index + 1);
                        }
                        names[d.index] = d.name;
                        ids[d.index] = d.id;
                        if (i + csz < s_esc.size() - 20) saw_start_before_close = true;
                    }
                    args[d.index] += d.arguments_delta;
                }
                if (ev.calls_closed) saw_calls_closed = true;
            }
            sp.finish();
            bool ok = saw_start_before_close && saw_calls_closed && names.size() == 2 &&
                      names[0] == "str_replace" && ids[0] == "t_0" &&
                      names[1] == "get_time" && args[1] == "{}";
            if (ok) {
                auto ja = nlohmann::json::parse(args[0]);
                ok = (ja["path"] == "src/main.ts" && ja["old_str"] == "const x = \"hello\\nworld\";" && ja["line"] == 42);
            }
            std::string lbl = "C05 incremental tool_deltas + calls_closed chunk_size=" + std::to_string(csz);
            check(ok, lbl.c_str());
        }
    }

    // 7. C05: DsmlTrieDrafter compile + contextual next-param proposal
    {
        auto enc = [](const std::string& s) {
            std::vector<int32_t> out;
            for (unsigned char c : s) out.push_back(static_cast<int32_t>(c));
            return out;
        };
        const std::string tools_j = R"([
            {"type":"function","function":{"name":"str_replace","parameters":{
                "type":"object",
                "properties":{"path":{"type":"string"},"old_str":{"type":"string"},"new_str":{"type":"string"}},
                "required":["path","old_str","new_str"]
            }}}
        ])";
        DsmlTrieDrafter trie;
        trie.compile(tools_j, enc, -1);
        check(trie.enabled() && trie.num_tools() == 1, "C05 DsmlTrieDrafter compiled 1 tool");

        DsmlDraftTracker tr;
        std::string hdr = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"str_replace\">";
        trie.observe_piece(tr, hdr);
        check(tr.active_tool_idx == 0 && tr.next_param_idx == 0, "C05 tracker identified active tool str_replace");

        auto h = enc(hdr);
        int32_t cur = h.back(); h.pop_back();
        std::vector<int32_t> drafts; std::vector<float> confs;
        int k1 = trie.draft(h, cur, tr, 999999, 64, 7, drafts, confs);
        auto exp_p0 = enc("\n<｜DSML｜ parameter name=\"path\" string=\"true\">");
        bool ok1 = (k1 == 7 && drafts.size() == 7 && std::equal(drafts.begin(), drafts.end(), exp_p0.begin()));
        check(ok1, "C05 DsmlTrieDrafter drafts first parameter header deterministically");

        trie.observe_piece(tr, "\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.cpp</｜DSML｜ parameter>");
        auto h2 = enc("</｜DSML｜ parameter>");
        int32_t cur2 = h2.back(); h2.pop_back();
        int k2 = trie.draft(h2, cur2, tr, 999999, 64, 7, drafts, confs);
        auto exp_p1 = enc("\n<｜DSML｜ parameter name=\"old_str\" string=\"true\">");
        bool ok2 = (k2 == 7 && drafts.size() == 7 && std::equal(drafts.begin(), drafts.end(), exp_p1.begin()));
        check(ok2, "C05 DsmlTrieDrafter contextually drafts 2nd parameter after param close");
    }

    // 8. C05: WorkspaceSymbolMatcher 2-gram boost inside DSML param values + 3-gram outside
    {
        WorkspaceSymbolMatcher sm;
        std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
        sm.init(prompt, true);
        sm.push(999);
        sm.push(20);
        std::vector<int32_t> d; std::vector<float> c;
        int ml_out = sm.draft(30, 0, 16, d, c, false);
        int ml_in = sm.draft(30, 0, 16, d, c, true);
        check(ml_out == 0 && ml_in == 2 && d.size() == 4 && d[0] == 40 && d[3] == 70,
              "C05 WorkspaceSymbolMatcher 2-gram boost inside DSML param value");
    }

    // 7. NEF-07 WideCopy: O(1) 8-gram collision bypass + adaptive widening ladder {7,11,15,23,31} + strict guards
    {
        WorkspaceSymbolMatcher sm;
        std::vector<int32_t> prompt;
        // True verbatim block of 80 tokens starting with a common 3-gram (100,101,102)
        for (int i = 0; i < 80; ++i) prompt.push_back(100 + i);
        // Flood 40 distracting copies of the same 3-gram (100,101,102) followed by noise (>32 probes!)
        for (int c = 0; c < 40; ++c) {
            prompt.push_back(100); prompt.push_back(101); prompt.push_back(102);
            prompt.push_back(5000 + c); prompt.push_back(6000 + c);
        }
        sm.init(prompt, true);

        // Push 7 tokens of the verbatim block (100..106) and draft at cur_tok=107 -> must hit O(1) 8-gram despite 40 3-gram collisions!
        for (int i = 0; i < 7; ++i) sm.push(100 + i);
        std::vector<int32_t> d; std::vector<float> c;
        int ml0 = sm.draft(107, 0, 31, d, c, false, true);
        check(ml0 == 8 && d.size() == 7 && d[0] == 108 && d[6] == 114,
              "NEF-07 8-gram bypasses 40 3-gram collisions and starts safely at K=7");

        // Full accept on K=7 widens to K=11 (M=12 bucket) on lone stream (allow_wide=true), stays K=7 if allow_wide=false
        sm.record_outcome(7, 7, true);
        for (int i = 7; i < 15; ++i) sm.push(100 + i);
        int ml_batch = sm.draft(115, 0, 31, d, c, false, false);
        check(ml_batch >= 8 && d.size() == 7, "NEF-07 allow_wide=false (B>1) stays capped at K=7");
        int ml1 = sm.draft(115, 0, 31, d, c, false, true);
        check(ml1 >= 8 && d.size() == 11 && d[0] == 116 && d[10] == 126,
              "NEF-07 streak=1 widens to K=11 (M=12 bucket)");

        // Climb ladder: streak=2 -> K=15, streak=3 -> K=23, streak=4 -> K=31 (M=32 bucket)
        sm.record_outcome(11, 11, true);
        int ml2 = sm.draft(115, 0, 31, d, c, false, true);
        check(ml2 >= 8 && d.size() == 15, "NEF-07 streak=2 widens to K=15 (M=16 bucket)");
        sm.record_outcome(15, 15, true);
        int ml3 = sm.draft(115, 0, 31, d, c, false, true);
        check(ml3 >= 8 && d.size() == 23, "NEF-07 streak=3 widens to K=23 (M=24 bucket)");
        sm.record_outcome(23, 23, true);
        int ml4 = sm.draft(115, 0, 31, d, c, false, true);
        check(ml4 >= 8 && d.size() == 31 && d[0] == 116 && d[30] == 146,
              "NEF-07 streak=4 widens to K=31 (M=32 bucket)");

        // Rejection resets streak immediately back to K=7
        sm.record_outcome(31, 4, true);
        int ml_reset = sm.draft(115, 0, 31, d, c, false, true);
        check(ml_reset >= 8 && d.size() == 7 && sm.full_copy_streak == 0,
              "NEF-07 rejection immediately resets WideCopy streak to K=7");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
