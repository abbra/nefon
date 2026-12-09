// Tool-call parameter decoding in Qwen4ChatEncoder::parse_tool_calls. CPU only.
//
// A boolean property that the model wrote as a Python literal used to leave the server
// as the string "True" and fail the caller's schema. Seen on a 134K-token agent
// conversation (tests/test_photon_prefix_e2e.py, T2 turns 3 and 4): the tool schema sat
// far back in the context and the model wrote True / False instead of true / false.
//
// usage: test_tool_call_params        Exit code: 0 = passed, 1 = failed.

#include "chat_encoder.hpp"
#include "json.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

json tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"write_file","description":"",
       "parameters":{"type":"object","properties":{
         "path":{"type":"string"},
         "overwrite":{"type":"boolean"},
         "recursive":{"type":"boolean"},
         "limit":{"type":"integer"},
         "label":{"type":"string"}}}}},
      {"type":"function","function":{"name":"no_schema",
       "parameters":{"type":"object","properties":{}}}}
    ])");
}

std::string call(const std::string& fn, const std::vector<std::pair<std::string, std::string>>& params) {
    std::string s = "<tool_call>\n<function=" + fn + ">\n";
    for (const auto& kv : params) {
        s += "<parameter=" + kv.first + ">\n" + kv.second + "\n</parameter>\n";
    }
    return s + "</function>\n</tool_call>";
}

// Arguments of the first parsed call; an empty value when nothing parsed.
json args_of(const std::string& content) {
    std::string clean;
    json calls;
    Qwen4ChatEncoder::parse_tool_calls(content, clean, calls, tools(), "call_");
    if (!calls.is_array() || calls.empty()) return json();
    return json::parse(calls[0]["function"]["arguments"].get<std::string>());
}

bool is_bool(const json& a, const char* key, bool want) {
    return a.is_object() && a.contains(key) && a[key].is_boolean() && a[key].get<bool>() == want;
}

} // namespace

int main() {
    std::printf("== tool call params ==\n");

    const json a = args_of(call("write_file", {{"path", "/tmp/a.txt"},
                                               {"overwrite", "True"},
                                               {"recursive", "False"},
                                               {"limit", "\"50\""},
                                               {"label", "true"}}));
    check(a["overwrite"].is_boolean() && a["overwrite"].get<bool>(), "boolean written as True decodes to true");
    check(a["recursive"].is_boolean() && !a["recursive"].get<bool>(), "boolean written as False decodes to false");
    check(a["limit"].is_number_integer() && a["limit"].get<int>() == 50, "integer written as a quoted string decodes to 50");
    check(a["label"].is_string() && a["label"].get<std::string>() == "true", "a string property keeps the text true as text");
    check(a["path"].is_string() && a["path"].get<std::string>() == "/tmp/a.txt", "a string property is unchanged");

    struct Text { const char* text; bool want; const char* what; };
    const Text cases[] = {
        {"yes", true, "yes decodes to true"},
        {"NO", false, "NO decodes to false"},
        {"1", true, "1 decodes to true"},
        {"0", false, "0 decodes to false"},
        {"\"TRUE\"", true, "a quoted TRUE decodes to true"},
        {" true ", true, "surrounding whitespace is ignored"},
        {"false", false, "JSON false stays false"},
    };
    for (const Text& c : cases) {
        check(is_bool(args_of(call("write_file", {{"overwrite", c.text}})), "overwrite", c.want), c.what);
    }

    const json unreadable = args_of(call("write_file", {{"overwrite", "maybe"}}));
    check(unreadable["overwrite"].is_string() && unreadable["overwrite"].get<std::string>() == "maybe",
          "a boolean the text does not settle stays text, so the caller sees it");
    const json unschemed = args_of(call("no_schema", {{"flag", "True"}}));
    check(unschemed["flag"].is_string() && unschemed["flag"].get<std::string>() == "True",
          "without a schema nothing is guessed");

    std::printf("== tool call params: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
