#include "dsv41_loop_guard.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace hf::dsv41;
using json = nlohmann::json;

struct DummyCall {
    std::string name;
    std::string arguments_json;
};

int main() {
    constexpr int32_t kThinkEnd = 128799;

    // 1. Disabled guard never triggers
    {
        Dsv41LoopGuard g;
        g.init(false, true, kThinkEnd);
        for (int r = 0; r < 20; ++r) {
            for (int32_t t = 100; t < 110; ++t) {
                assert(g.observe(t, "loop ") == Dsv41LoopGuard::Action::None);
            }
        }
    }

    // 2. Guard A1: 8-gram cycle inside <think> triggers ForceCloseThink
    {
        Dsv41LoopGuard g;
        g.init(true, true, kThinkEnd);
        bool triggered = false;
        for (int r = 0; r < 10 && !triggered; ++r) {
            for (int32_t t = 500; t < 512; ++t) {
                auto act = g.observe(t, "tok" + std::to_string(t) + " ");
                if (act == Dsv41LoopGuard::Action::ForceCloseThink) {
                    triggered = true;
                    break;
                }
                assert(act == Dsv41LoopGuard::Action::None);
            }
        }
        assert(triggered && g.think_loop_triggered() && g.think_closed());
    }

    // 3. Guard A2: Repeated clause (>= 3x) inside <think> triggers ForceCloseThink
    {
        Dsv41LoopGuard g;
        g.init(true, true, kThinkEnd);
        bool triggered = false;
        const std::vector<std::string> pieces = {
            "Let me check ", "the timeout constant ", "in auth.py again.\n"
        };
        int32_t unique_tok = 1000;
        for (int r = 0; r < 4 && !triggered; ++r) {
            for (const auto& pc : pieces) {
                auto act = g.observe(unique_tok++, pc);
                if (act == Dsv41LoopGuard::Action::ForceCloseThink) {
                    triggered = true;
                    break;
                }
            }
        }
        assert(triggered && g.think_loop_triggered());
    }

    // 4. Guard A3: Self-doubt hesitation spiral triggers ForceCloseThink
    {
        Dsv41LoopGuard g;
        g.init(true, true, kThinkEnd);
        bool triggered = false;
        int32_t tok = 2000;
        for (int i = 0; i < 350 && !triggered; ++i) {
            std::string pc = (i % 25 == 0) ? " Wait, " : ("step" + std::to_string(i) + " ");
            auto act = g.observe(tok++, pc);
            if (act == Dsv41LoopGuard::Action::ForceCloseThink) {
                triggered = true;
                break;
            }
        }
        assert(triggered && g.think_loop_triggered());
    }

    // 5. Normal long reasoning does NOT false-trigger
    {
        Dsv41LoopGuard g;
        g.init(true, true, kThinkEnd);
        for (int i = 0; i < 600; ++i) {
            std::string pc = "distinct_reasoning_token_" + std::to_string(i) + ((i % 15 == 0) ? ".\n" : " ");
            assert(g.observe(5000 + i, pc) == Dsv41LoopGuard::Action::None);
        }
        assert(g.observe(kThinkEnd, "</think>") == Dsv41LoopGuard::Action::None);
        assert(g.think_closed() && !g.think_loop_triggered());
    }

    // 6. Guard C: Post-think 16-gram tail repetition triggers ForceStop
    {
        Dsv41LoopGuard g;
        g.init(true, false, kThinkEnd);
        bool stopped = false;
        for (int r = 0; r < 10 && !stopped; ++r) {
            for (int32_t t = 700; t < 720; ++t) {
                auto act = g.observe(t, "x ");
                if (act == Dsv41LoopGuard::Action::ForceStop) {
                    stopped = true;
                    break;
                }
                assert(act == Dsv41LoopGuard::Action::None);
            }
        }
        assert(stopped && g.tail_loop_triggered());
    }

    // 7. Guard B: Multi-turn read-only tool-check loop detection + mutation reset
    {
        json msgs = json::array({
            {{"role", "user"}, {"content", "Check ENABLE_LEGACY_V1 in /app/src"}},
            {{"role", "assistant"}, {"tool_calls", json::array({
                {{"id", "c1"}, {"type", "function"}, {"function", {{"name", "grep_search"}, {"arguments", "{\"path\":\"/app/src\",\"pattern\":\"ENABLE_LEGACY_V1\"}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "0 matches"}},
            {{"role", "assistant"}, {"tool_calls", json::array({
                {{"id", "c2"}, {"type", "function"}, {"function", {{"name", "grep_search"}, {"arguments", "{\"pattern\":\"ENABLE_LEGACY_V1\",\"path\":\"/app/src\"}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "0 matches"}}
        });
        auto st = Dsv41ToolLoopState::analyze_openai_messages(msgs);
        assert(st.blocked_sigs.size() == 1);
        // Same canonical args (even reordered JSON keys) -> blocked
        assert(st.all_calls_blocked(std::vector<DummyCall>{{"grep_search", "{\"pattern\": \"ENABLE_LEGACY_V1\", \"path\": \"/app/src\"}"}}));
        // Pivoting to .env.example -> NOT blocked
        assert(!st.all_calls_blocked(std::vector<DummyCall>{{"grep_search", "{\"pattern\":\"ENABLE_LEGACY_V1\",\"path\":\"/app/.env.example\"}"}}));

        // After a mutating edit, prior read-only checks must NOT block a single verification read
        json msgs_mut = json::array({
            {{"role", "user"}, {"content", "Edit auth.py"}},
            {{"role", "assistant"}, {"tool_calls", json::array({
                {{"id", "c1"}, {"type", "function"}, {"function", {{"name", "read_file"}, {"arguments", "{\"path\":\"auth.py\"}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "JWT_TTL=300"}},
            {{"role", "assistant"}, {"tool_calls", json::array({
                {{"id", "c2"}, {"type", "function"}, {"function", {{"name", "str_replace"}, {"arguments", "{\"path\":\"auth.py\",\"old_str\":\"300\",\"new_str\":\"900\"}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "OK"}},
            {{"role", "assistant"}, {"tool_calls", json::array({
                {{"id", "c3"}, {"type", "function"}, {"function", {{"name", "read_file"}, {"arguments", "{\"path\":\"auth.py\"}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "c3"}, {"content", "JWT_TTL=900"}}
        });
        auto st_mut = Dsv41ToolLoopState::analyze_openai_messages(msgs_mut);
        assert(st_mut.blocked_sigs.empty());
    }

    // 8. Regression: Structured code / HTML test-case table inside DSML tool call must NOT false-trigger Guard C
    {
        Dsv41LoopGuard g;
        g.init(true, false, kThinkEnd);
        const std::string dsml_open = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke name=\"apply_patch\">";
        assert(g.observe(9000, dsml_open) == Dsv41LoopGuard::Action::None);
        // 12 rows sharing an identical 16-token boilerplate suffix (`>x</a>', '<a>x</a>'),\n+    ('<a href="`)
        // with distinct payloads in between — previously false-triggered non-contiguous 16-gram Guard C!
        for (int row = 0; row < 12; ++row) {
            assert(g.observe(9100 + row, "payload_" + std::to_string(row)) == Dsv41LoopGuard::Action::None);
            for (int32_t b = 800; b < 816; ++b) {
                assert(g.observe(b, "x") == Dsv41LoopGuard::Action::None);
            }
        }
        assert(!g.tail_loop_triggered());
    }

    std::printf("test_dsv41_loop_guard: ALL 8 SUITES PASSED!\n");
    return 0;
}
