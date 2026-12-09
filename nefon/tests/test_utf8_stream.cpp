// Utf8StreamDecoder: streaming text must stay valid UTF-8, whatever the model emits. CPU only.
//
// A Vietnamese reply on the main branch ended as HTTP 500: the decoder passed a stray
// continuation byte through, and the end of a generation cut inside a codepoint was
// returned by flush(); nlohmann::json refused to serialize either (type_error.316).
//
// usage: test_utf8_stream        Exit code: 0 = passed, 1 = failed.

#include "tokenizer.hpp"

#include <cstdio>
#include <string>

using namespace hf;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

} // namespace

int main() {
    std::printf("== utf8 stream ==\n");
    {
        Utf8StreamDecoder d;
        const std::string a = d.push("H");
        const std::string b = d.push("\xE1\xBA\xA3");  // ậ (3 bytes)
        check(a == "H" && b == "\xE1\xBA\xA3", "whole characters pass through");
    }
    {   // a codepoint split across two pushes
        Utf8StreamDecoder d;
        const std::string a = d.push("x\xE1" "\xBA");
        const std::string b = d.push("\xA3y");
        check(a == "x" && b == "\xE1\xBA\xA3y", "a codepoint split across pushes is joined");
    }
    {   // the generation stops inside a codepoint
        Utf8StreamDecoder d;
        const std::string a = d.push("ok\xE1" "\xBA");
        const std::string f = d.flush();
        check(a == "ok" && f.empty(), "flush() drops the codepoint the generation cut");
    }
    {   // a stray continuation byte in the middle of text
        Utf8StreamDecoder d;
        const std::string a = d.push("a\x97" "b");
        check(a == "ab", "a stray continuation byte is not emitted");
    }
    {   // stray byte right after a held partial codepoint
        Utf8StreamDecoder d;
        const std::string a = d.push("\xE2\x82");     // start of the euro sign, incomplete
        const std::string b = d.push("\x97z");
        // the held lead bytes are followed by a byte that cannot continue them: nothing
        // valid can come out of that prefix, and z must still arrive.
        check(b.find('z') != std::string::npos, "text after a broken sequence still arrives");
    }
    std::printf("== utf8 stream: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
