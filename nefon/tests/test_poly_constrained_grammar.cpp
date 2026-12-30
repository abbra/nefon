// Unit tests for the native C++20 constrained-decoding grammar engine (CPU only).
// Exit code: 0 = passed, 1 = failed.
//
// Covers: NEFON_CONSTRAINED_GRAMMAR / NEFON_TOOL_GRAMMAR toggles, response_format
// parsing, `json_object` accept/reject + full masked rollout, nested `json_schema`
// rollout validated with nlohmann::json against the schema, the Qwen4 XML tool-call
// grammar including ` thinking...</think>`, invalid function/parameter name masking,
// forced-token detection, host logit masking/sampling, and a 248,320-token
// `us/token` microbenchmark of the cached per-step bitmask.

#include "constrained_grammar.hpp"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

// ---------------------------------------------------------------------------
// Synthetic 248,320-token vocabulary
// ---------------------------------------------------------------------------

constexpr int kVocab = 248320;
constexpr int kSpecials = 8;

struct SynthVocab {
    // Shared ownership so the decoder lambda can capture it safely.
    std::shared_ptr<const std::vector<std::string>> toks;
    std::shared_ptr<const GrammarVocabIndex> index;
    int eos = kVocab - kSpecials;
};

std::shared_ptr<const GrammarVocabIndex> index_from(
    const std::shared_ptr<const std::vector<std::string>>& toks, int eos, int specials) {
    const int n = static_cast<int>(toks->size());
    const int first_special = n - specials;
    return GrammarVocabIndex::from_decoder(
        n, eos, [toks](int64_t i) { return (*toks)[static_cast<size_t>(i)]; },
        [first_special](int64_t i) { return i >= first_special; });
}

const char* kSeedTokens[] = {
    // Structural / JSON fragments.
    "{", "}", "[", "]", ":", ",", "\"", "\\", " ", "\n", "\t", "true", "false", "null",
    "\": ", "\", \"", "{\"", "\"}", ": ", "}, ", "}, \"", "], ", "0", "1", "2", "3", "7",
    "10", "36", "42", "123", "-1", "-1.5", "1.5", "0.5", "1e3",
    // Object keys used by the schema tests.
    "name", "age", "active", "color", "tags", "meta", "score", "flag", "city", "days",
    "\"name\"", "\"age\"", "\"active\"", "\"color\"", "\"tags\"", "\"meta\"", "\"score\"",
    "\"flag\"", "\"city\"", "\"days\"", "\"unit\"",
    // String values.
    "red", "green", "blue", "\"red\"", "\"green\"", "ada", "ada\"", "Berlin", "Berlin\"",
    "celsius", "fahrenheit", "x", "y",
    // Qwen4 XML tool-call grammar.
    "<", ">", "/", "=", "<tool_call>", "</tool_call>", "<function=", "</function>",
    "<parameter=", "</parameter>", "tool_call", "function", "parameter",
    "get_weather", "get_weather>", "delete_all", "delete_all>", "secret", "unit>",
    "\n<parameter=", "\n</parameter>", "\n</function>\n</tool_call>", ">\n",
    " thought", "thinking", "We", "We need", " need", " weather", "天气",
};

SynthVocab make_synth_vocab() {
    SynthVocab v;
    auto toks = std::make_shared<std::vector<std::string>>();
    toks->reserve(kVocab);
    for (const char* s : kSeedTokens) toks->emplace_back(s);
    for (int c = 0x20; c <= 0x7E; ++c) {
        std::string s(1, static_cast<char>(c));
        if (std::find(toks->begin(), toks->end(), s) == toks->end()) toks->push_back(s);
    }
    // Filler: short plain spans, numeric spans, quoted spans and a few very long
    // tokens (exercise the simulation length cap and the numeric bucket).
    int n = 0;
    while (static_cast<int>(toks->size()) < kVocab - kSpecials) {
        const int kind = n % 5;
        std::string s;
        if (kind == 0) {
            s = "zz" + std::to_string(n);
        } else if (kind == 1) {
            s = std::to_string(n);
        } else if (kind == 2) {
            s = "\"zz" + std::to_string(n) + "\"";
        } else if (kind == 3) {
            s = "word" + std::to_string(n) + " ";
        } else {
            s.assign(40, static_cast<char>('a' + (n % 26)));
        }
        if (toks->size() < static_cast<size_t>(kVocab - kSpecials)) toks->push_back(s);
        ++n;
    }
    // Tokenizer specials: last `kSpecials` ids (EOS is the first of them).
    const char* specials[kSpecials] = {
        "<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|image_pad|>",
        "<|video_pad|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
    };
    for (int i = 0; i < kSpecials; ++i) toks->emplace_back(specials[i]);
    v.toks = toks;
    v.index = index_from(v.toks, v.eos, kSpecials);
    return v;
}

// Small deterministic vocabulary for forced-token / minimal-state tests.
SynthVocab make_tiny_vocab(std::vector<std::string> toks_in) {
    SynthVocab v;
    auto toks = std::make_shared<std::vector<std::string>>(std::move(toks_in));
    v.eos = static_cast<int>(toks->size());
    toks->push_back("<|im_end|>");
    toks->push_back("<|endoftext|>");
    v.toks = toks;
    v.index = index_from(v.toks, v.eos, 2);
    return v;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

size_t count_mask_bits(const ConstrainedGrammar& g, const uint32_t* mask) {
    size_t n = 0;
    for (int i = 0; i < g.vocab().vocab_size; ++i) {
        if (((mask[i >> 5] >> (i & 31)) & 1u) != 0u) ++n;
    }
    return n;
}

bool mask_allows(const ConstrainedGrammar& g, const uint32_t* mask, int64_t id) {
    (void)g;
    return ((mask[id >> 5] >> (id & 31)) & 1u) != 0u;
}

int64_t find_token(const GrammarVocabIndex& idx, std::string_view text) {
    auto it = idx.token_lookup.find(std::string(text));
    return it == idx.token_lookup.end() ? -1 : it->second;
}

struct Rollout {
    std::string text;
    int steps = 0;
    int forced_states = 0;
    int forced_mismatch = 0;
    bool diverged = false;
    std::string divergence;
};

// Greedy masked rollout that "wants" to emit `expected`: at every step the logits
// boost the longest vocabulary token that continues `expected`, the mask is applied
// and the argmax is committed. Any grammar bug shows up as a divergence.
Rollout rollout_expected(const GrammarVocabIndex& idx, ConstrainedGrammar& g,
                         std::string_view expected, int extra_steps = 0) {
    Rollout r;
    std::vector<float> logits(static_cast<size_t>(idx.vocab_size), 0.0f);
    size_t pos = 0;
    const int max_steps = static_cast<int>(expected.size()) + 8 + extra_steps;
    for (int step = 0; step < max_steps; ++step) {
        const uint32_t* mask = g.mask();
        ++r.steps;
        int64_t forced = -2;
        const int32_t fs = g.try_get_forced_token(forced);
        if (fs == 1) ++r.forced_states;
        if (pos >= expected.size()) {
            // Everything emitted: only EOS may remain.
            if (mask_allows(g, mask, idx.eos_token)) {
                if (!g.accept_token(idx.eos_token)) ++r.forced_mismatch;
                return r;
            }
            r.diverged = true;
            r.divergence = "expected EOS, tokens still allowed at end of rollout";
            return r;
        }
        // Longest vocabulary token that continues the expected text.
        const std::string_view rest = expected.substr(pos, 64);
        int64_t want = -1;
        for (size_t k = rest.size(); k > 0; --k) {
            const int64_t id = find_token(idx, rest.substr(0, k));
            if (id >= 0) { want = id; break; }
        }
        if (want < 0) {
            r.diverged = true;
            r.divergence = "no vocabulary token continues the expectation";
            return r;
        }
        if (fs == 1 && forced != want) ++r.forced_mismatch;
        if (!mask_allows(g, mask, want)) {
            r.diverged = true;
            r.divergence = "wanted token masked out at byte " + std::to_string(pos) + ": " +
                           std::string(idx.token_bytes[static_cast<size_t>(want)]);
            return r;
        }
        std::fill(logits.begin(), logits.end(), 0.0f);
        logits[static_cast<size_t>(want)] = 10.0f;
        uint64_t rng = 0x5DEECE66Dull + static_cast<uint64_t>(step);
        const int64_t picked = sample_masked_token(logits.data(), idx.vocab_size, mask,
                                                   0.0f, 1.0f, 0, rng);
        if (picked != want) {
            r.diverged = true;
            r.divergence = "sampler disagreed with the boosted token";
            return r;
        }
        if (!g.accept_token(picked)) {
            r.diverged = true;
            r.divergence = "engine rejected the token it allowed";
            return r;
        }
        const std::string& emitted = idx.token_bytes[static_cast<size_t>(picked)];
        r.text += emitted;
        pos += emitted.size();
    }
    r.diverged = true;
    r.divergence = "rollout exceeded the expected length";
    return r;
}

// Minimal JSON Schema conformance checker for the subset under test.
bool schema_conforms(const json& schema, const json& value, std::string& why) {
    if (!schema.is_object()) return true;
    if (schema.contains("enum") && schema["enum"].is_array()) {
        bool found = false;
        for (const auto& v : schema["enum"]) {
            if (v == value) { found = true; break; }
        }
        if (!found) { why = "enum mismatch"; return false; }
    }
    const std::string type = schema.value("type", "");
    if (type == "object" || (type.empty() && schema.contains("properties"))) {
        if (!value.is_object()) { why = "expected object"; return false; }
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto& r : schema["required"]) {
                if (!value.contains(r.get<std::string>())) { why = "missing required " + r.get<std::string>(); return false; }
            }
        }
        const bool additional = schema.value("additionalProperties", true);
        if (schema.contains("properties") && schema["properties"].is_object()) {
            for (auto it = value.begin(); it != value.end(); ++it) {
                if (schema["properties"].contains(it.key())) {
                    if (!schema_conforms(schema["properties"][it.key()], it.value(), why)) return false;
                } else if (!additional) {
                    why = "unexpected property " + it.key();
                    return false;
                }
            }
        }
        return true;
    }
    if (type == "array") {
        if (!value.is_array()) { why = "expected array"; return false; }
        if (schema.contains("items")) {
            for (const auto& v : value) {
                if (!schema_conforms(schema["items"], v, why)) return false;
            }
        }
        return true;
    }
    if (type == "string") {
        if (!value.is_string()) { why = "expected string"; return false; }
        const std::string s = value.get<std::string>();
        if (schema.contains("minLength") && static_cast<int>(s.size()) < schema["minLength"].get<int>()) {
            why = "shorter than minLength";
            return false;
        }
        if (schema.contains("maxLength") && static_cast<int>(s.size()) > schema["maxLength"].get<int>()) {
            why = "longer than maxLength";
            return false;
        }
        return true;
    }
    if (type == "integer") {
        if (!value.is_number_integer()) { why = "expected integer"; return false; }
        return true;
    }
    if (type == "number") {
        if (!value.is_number()) { why = "expected number"; return false; }
        return true;
    }
    if (type == "boolean") {
        if (!value.is_boolean()) { why = "expected boolean"; return false; }
        return true;
    }
    if (type == "null") {
        if (!value.is_null()) { why = "expected null"; return false; }
        return true;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_toggles_and_response_format() {
    std::printf("toggles + response_format parsing\n");
    check(constrained_grammar_env_enabled(nullptr), "unset NEFON_CONSTRAINED_GRAMMAR enables");
    check(constrained_grammar_env_enabled("1"), "NEFON_CONSTRAINED_GRAMMAR=1 enables");
    check(!constrained_grammar_env_enabled("0"), "NEFON_CONSTRAINED_GRAMMAR=0 disables");
    check(constrained_grammar_enabled() == constrained_grammar_env_enabled(std::getenv("NEFON_CONSTRAINED_GRAMMAR")),
          "cached constrained-grammar toggle matches the environment");
    const char* tg = std::getenv("NEFON_TOOL_GRAMMAR");
    check(tool_grammar_enabled() == (tg && tg[0] && std::string_view(tg) != "0"),
          "cached tool-grammar toggle matches the environment");

    ResponseFormatSpec none = ResponseFormatSpec::parse(json::object());
    check(none.kind == ResponseFormatSpec::Kind::None && !none.active(), "absent response_format stays unconstrained");
    check(ResponseFormatSpec::parse(json{{"response_format", {{"type", "text"}}}}).kind ==
              ResponseFormatSpec::Kind::None, "response_format text is unconstrained");

    ResponseFormatSpec obj = ResponseFormatSpec::parse(json{{"response_format", {{"type", "json_object"}}}});
    check(obj.kind == ResponseFormatSpec::Kind::JsonObject && obj.active(), "json_object parsed");

    json schema_body = {{"response_format",
                         {{"type", "json_schema"},
                          {"json_schema", {{"name", "answer"}, {"schema", {{"type", "object"}}}}}}}};
    ResponseFormatSpec sch = ResponseFormatSpec::parse(schema_body);
    check(sch.kind == ResponseFormatSpec::Kind::JsonSchema && sch.schema["type"] == "object",
          "json_schema wrapper + schema parsed");

    json bad = {{"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "x"}}}}}};
    bool threw = false;
    try {
        ResponseFormatSpec::parse(bad);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "json_schema without a schema throws");

    threw = false;
    try {
        ResponseFormatSpec::parse(json{{"response_format", {{"type", "xml"}}}});
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "unknown response_format type throws");
}

void test_json_object_accept_reject(const SynthVocab& v) {
    std::printf("json_object acceptance / rejection\n");
    {
        auto g = ConstrainedGrammar::json_object(v.index);
        check(g->accept_token(find_token(*v.index, "{")), "json_object accepts '{'");
        check(g->accept_token(find_token(*v.index, "\"")), "json_object accepts a key quote");
        check(g->accept_token(find_token(*v.index, "a")), "json_object accepts a key char");
        check(g->accept_token(find_token(*v.index, "\"")), "json_object closes the key");
        check(g->accept_token(find_token(*v.index, ":")), "json_object accepts ':'");
        check(g->accept_token(find_token(*v.index, "1")), "json_object accepts a number value");
        check(g->accept_token(find_token(*v.index, "}")), "json_object closes");
        check(g->can_finish(), "json_object can finish after '}'");
        check(g->accept_token(v.eos), "json_object accepts EOS at the end");
        check(g->finished(), "json_object finished after EOS");
    }
    {
        auto g = ConstrainedGrammar::json_object(v.index);
        const uint32_t* mask = g->mask();
        check(!mask_allows(*g, mask, v.eos), "EOS masked before any value");
        check(!mask_allows(*g, mask, find_token(*v.index, "true")), "'true' masked at the root (object required)");
        check(mask_allows(*g, mask, find_token(*v.index, "{")), "'{' allowed at the root");
    }
    {
        auto g = ConstrainedGrammar::json_object(v.index);
        check(g->accept_token(find_token(*v.index, "{")), "accepts '{'");
        check(g->accept_token(find_token(*v.index, "\"")), "accepts key quote");
        check(g->accept_token(find_token(*v.index, "a")), "accepts key char");
        check(g->accept_token(find_token(*v.index, "\"")), "closes key");
        check(g->accept_token(find_token(*v.index, ":")), "accepts ':'");
        check(!g->accept_token(find_token(*v.index, "}")), "'}' rejected where a value is required");
        check(g->failed(), "grammar reports the violation");
    }
    {
        auto g = ConstrainedGrammar::json_object(v.index);
        g->accept_text("{\"a\": 1");
        check(!g->accept_text(",]"), "trailing comma before ']' rejected");
    }
    {
        auto g = ConstrainedGrammar::json_object(v.index);
        check(!g->accept_text("[1, 2]"), "root array rejected by json_object");
        auto g2 = ConstrainedGrammar::json_object(v.index);
        check(!g2->accept_text("{\"a\": 01}"), "leading zero rejected");
        auto g3 = ConstrainedGrammar::json_object(v.index);
        check(!g3->accept_text("{\"a\": 1.}"), "incomplete fraction rejected");
    }
}

void test_json_object_rollout(const SynthVocab& v) {
    std::printf("json_object full rollout\n");
    auto g = ConstrainedGrammar::json_object(v.index);
    const std::string expected = "{\"delta\": {\"ok\": true, \"n\": -1.5, \"s\": \"hi\"}, \"list\": [1, 2]}";
    Rollout r = rollout_expected(*v.index, *g, expected);
    check(!r.diverged, "rollout completes without divergence");
    if (r.diverged) std::printf("       divergence: %s\n", r.divergence.c_str());
    check(r.text == expected, "emitted text equals the expected JSON object");
    check(g->finished(), "rollout ended with EOS");
    check(!g->failed(), "no grammar violation during the rollout");
    json parsed = json::parse(r.text, nullptr, false);
    check(!parsed.is_discarded() && parsed.is_object(), "rollout output parses as a JSON object");
}

json nested_schema() {
    return json::parse(R"({
      "type": "object",
      "properties": {
        "name":   {"type": "string", "minLength": 2, "maxLength": 8},
        "age":    {"type": "integer"},
        "active": {"type": "boolean"},
        "color":  {"type": "string", "enum": ["red", "green", "blue"]},
        "tags":   {"type": "array", "items": {"type": "string", "maxLength": 4}},
        "meta":   {
          "type": "object",
          "properties": {"score": {"type": "number"}, "flag": {"type": "boolean"}},
          "required": ["score"],
          "additionalProperties": false
        }
      },
      "required": ["name", "age", "active", "color", "tags", "meta"],
      "additionalProperties": false
    })");
}

void test_json_schema_rollout(const SynthVocab& v) {
    std::printf("nested json_schema rollout\n");
    const json schema = nested_schema();
    auto g = ConstrainedGrammar::json_schema(v.index, schema);
    const std::string expected =
        "{\"active\": true, \"age\": 36, \"color\": \"green\", \"meta\": {\"flag\": false, \"score\": 1.5}, "
        "\"name\": \"ada\", \"tags\": [\"x\", \"y\"]}";
    Rollout r = rollout_expected(*v.index, *g, expected);
    check(!r.diverged, "schema rollout completes without divergence");
    if (r.diverged) std::printf("       divergence: %s\n", r.divergence.c_str());
    check(r.text == expected, "emitted text equals the expected schema instance");
    const json parsed = json::parse(r.text, nullptr, false);
    check(!parsed.is_discarded(), "schema rollout parses with nlohmann::json");
    std::string why;
    check(schema_conforms(schema, parsed, why), "schema rollout conforms to the schema");
    if (!why.empty()) std::printf("       conformance: %s\n", why.c_str());

    // Required-property enforcement: '}' before every required property is emitted.
    auto g2 = ConstrainedGrammar::json_schema(v.index, schema);
    check(g2->accept_text("{\"age\": 3"), "partial instance accepted");
    const uint32_t* m = g2->mask();
    check(!mask_allows(*g2, m, find_token(*v.index, "}")), "'}' masked while required properties are missing");
    check(!mask_allows(*g2, m, find_token(*v.index, ",")) == false,
          "comma still allowed towards another property");

    // Enum enforcement.
    auto g3 = ConstrainedGrammar::json_schema(v.index, schema);
    g3->accept_text("{\"active\": true, \"age\": 1, \"color\": \"re");
    const uint32_t* m3 = g3->mask();
    check(!mask_allows(*g3, m3, find_token(*v.index, "x")), "enum rejects a non-enum character after \"re");
    check(mask_allows(*g3, m3, find_token(*v.index, "d")), "enum accepts 'd' completing \"red\"");

    // additionalProperties: false rejects unknown keys.
    auto g4 = ConstrainedGrammar::json_schema(v.index, schema);
    check(g4->accept_text("{\""), "object key start accepted");
    const uint32_t* m4 = g4->mask();
    check(!mask_allows(*g4, m4, find_token(*v.index, "z")), "unknown key char masked with additionalProperties:false");

    // Boolean / integer typing.
    auto g5 = ConstrainedGrammar::json_schema(v.index, schema);
    check(g5->accept_text("{\"active\": "), "boolean value position reached");
    const uint32_t* m5 = g5->mask();
    check(mask_allows(*g5, m5, find_token(*v.index, "true")), "boolean true allowed");
    check(!mask_allows(*g5, m5, find_token(*v.index, "123")), "number masked where a boolean is required");
}

void test_schema_anyof(const SynthVocab& v) {
    std::printf("anyOf / null unions\n");
    const json schema = json::parse(R"({
      "type": "object",
      "properties": {
        "v": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}
      },
      "required": ["v"]
    })");
    auto g = ConstrainedGrammar::json_schema(v.index, schema);
    check(g->accept_text("{\"v\": \"ok\"}"), "anyOf string branch accepted");
    auto g2 = ConstrainedGrammar::json_schema(v.index, schema);
    check(g2->accept_text("{\"v\": 12}"), "anyOf integer branch accepted");
    auto g3 = ConstrainedGrammar::json_schema(v.index, schema);
    check(g3->accept_text("{\"v\": null}"), "anyOf null branch accepted");
    auto g4 = ConstrainedGrammar::json_schema(v.index, schema);
    check(!g4->accept_text("{\"v\": true}"), "anyOf rejects a boolean");
}

json tool_defs() {
    return json::parse(R"([
      {"type": "function", "function": {
        "name": "get_weather", "description": "Weather lookup",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
          "required": ["city", "days"]}}},
      {"type": "function", "function": {
        "name": "delete_all", "description": "Destructive",
        "parameters": {"type": "object", "properties": {"secret": {"type": "string"}}}}}
    ])");
}

const char* kExpectedToolXml =
    "<tool_call>\n"
    "<function=get_weather>\n"
    "<parameter=city>\n"
    "Berlin\n"
    "</parameter>\n"
    "<parameter=days>\n"
    "3\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>";

void test_xml_tool_grammar(const SynthVocab& v) {
    std::printf("Qwen4 XML tool-call grammar (no thinking)\n");
    ConstrainedGrammar::Options opt;
    opt.require_tool_call = true;
    auto g = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), opt);
    Rollout r = rollout_expected(*v.index, *g, kExpectedToolXml);
    check(!r.diverged, "tool-call rollout completes without divergence");
    if (r.diverged) std::printf("       divergence: %s\n", r.divergence.c_str());
    check(r.text == kExpectedToolXml, "emitted XML equals the canonical Qwen4 tool call");
    check(g->finished() && !g->failed(), "tool-call rollout ended cleanly");

    // Structure enforcement at the root: no prose, no EOS before a tool call.
    auto g2 = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), opt);
    const uint32_t* m = g2->mask();
    check(!mask_allows(*g2, m, v.eos), "EOS masked while tool_choice requires a call");
    check(!mask_allows(*g2, m, find_token(*v.index, "We")), "prose masked at the tool-call root");
    check(mask_allows(*g2, m, find_token(*v.index, "<tool_call>")), "'<tool_call>' allowed");
    check(g2->forced_literal().empty(), "no forced literal at the tool-call root");

    // Function names: only registered ones (forced tool narrows further).
    auto g3 = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), opt);
    g3->accept_text("<tool_call>\n<function=");
    const uint32_t* m3 = g3->mask();
    check(mask_allows(*g3, m3, find_token(*v.index, "get_weather")), "'get_weather' allowed");
    check(mask_allows(*g3, m3, find_token(*v.index, "delete_all")), "'delete_all' allowed without a forced tool");

    ConstrainedGrammar::Options forced = opt;
    forced.forced_tool = "get_weather";
    auto g4 = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), forced);
    g4->accept_text("<tool_call>\n<function=");
    const uint32_t* m4 = g4->mask();
    check(mask_allows(*g4, m4, find_token(*v.index, "get_weather")), "forced tool name allowed");
    check(!mask_allows(*g4, m4, find_token(*v.index, "delete_all")), "unregistered/other function name masked");
    check(!mask_allows(*g4, m4, find_token(*v.index, "secret")), "parameter name masked in the function-name slot");

    // Parameter names: only the declared ones, in declaration order.
    g4->accept_text("get_weather>\n<parameter=");
    const uint32_t* m5 = g4->mask();
    check(mask_allows(*g4, m5, find_token(*v.index, "city")), "'city' parameter allowed");
    check(!mask_allows(*g4, m5, find_token(*v.index, "secret")), "'secret' parameter masked");
    check(!mask_allows(*g4, m5, find_token(*v.index, "delete_all")), "function name masked in the parameter slot");

    // Parameter typing: numbers where the schema says integer.
    g4->accept_text("city>\nBerlin\n</parameter>\n<parameter=days>\n");
    const uint32_t* m6 = g4->mask();
    check(mask_allows(*g4, m6, find_token(*v.index, "3")), "integer parameter accepts a digit");
    check(!mask_allows(*g4, m6, find_token(*v.index, "Berlin")), "string value masked for an integer parameter");

    // Enum parameter.
    g4->accept_text("3\n</parameter>\n<parameter=unit>\n");
    const uint32_t* m7 = g4->mask();
    check(mask_allows(*g4, m7, find_token(*v.index, "celsius")), "enum parameter accepts 'celsius'");
    check(!mask_allows(*g4, m7, find_token(*v.index, "Berlin")), "enum parameter rejects other text");

    // Literal jump-forward surface.
    auto g5 = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), opt);
    g5->accept_text("<tool_call>\n<");
    check(g5->forced_literal() == "function=", "forced literal after '<' is \"function=\"");
    g5->accept_text("function=get_weather>\n");
    g5->accept_text("<parameter=city>\nBerlin\n</par");
    check(g5->forced_literal() == "ameter>", "forced literal tracks a partially matched tag");
}

// Helpers for the Qwen4 thinking tags. The angle brackets are built from string
// fragments so the tags in this file are unambiguous to read and to grep.
std::string think_open_tag() { return std::string("<") + "think" + ">"; }
std::string think_close_tag() { return std::string("<") + "/think" + ">"; }

void test_xml_tool_grammar_thinking(const SynthVocab& v) {
    std::printf("Qwen4 XML tool-call grammar with a reasoning block\n");
    ConstrainedGrammar::Options opt;
    opt.require_tool_call = true;
    opt.allow_think = true;
    auto g = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), opt);
    const std::string expected = think_open_tag() + "We need weather for Berlin." + think_close_tag() + "\n" +
                                 std::string(kExpectedToolXml);
    Rollout r = rollout_expected(*v.index, *g, expected);
    check(!r.diverged, "think + tool-call rollout completes without divergence");
    if (r.diverged) std::printf("       divergence: %s\n", r.divergence.c_str());
    check(r.text == expected, "emitted think block + tool call match");

    // Reasoning body is free-form, but EOS stays masked until a tool call exists.
    auto g2 = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), opt);
    check(g2->accept_text(think_open_tag()), "think opener accepted");
    const uint32_t* m = g2->mask();
    check(mask_allows(*g2, m, find_token(*v.index, "We")), "free text allowed inside the reasoning block");
    check(!mask_allows(*g2, m, v.eos), "EOS masked inside the reasoning block");
    check(g2->accept_text("任意 UTF-8 推理文本 天气不错"), "arbitrary UTF-8 reasoning accepted");
    check(g2->accept_text(think_close_tag() + "\n"), "reasoning block closes");
    check(!g2->can_finish(), "EOS still masked after reasoning without a tool call");

    // Without allow_think the think opener is rejected.
    ConstrainedGrammar::Options no_think;
    no_think.require_tool_call = true;
    auto g3 = ConstrainedGrammar::xml_tool_calls(v.index, tool_defs(), no_think);
    check(!g3->accept_text(think_open_tag()), "think opener rejected when thinking is disabled");
}

void test_forced_tokens(const SynthVocab& tiny) {
    std::printf("forced-token fast path\n");
    // One required property and additionalProperties:false => the only legal
    // continuation after '{' is the key quote, and the key itself is deterministic.
    const json schema = json::parse(R"({"type":"object","properties":{"a":{"type":"integer"}},
                                      "required":["a"],"additionalProperties":false})");
    auto g = ConstrainedGrammar::json_schema(tiny.index, schema);
    const uint32_t* m0 = g->mask();
    check(count_mask_bits(*g, m0) == 1, "tiny vocab root has a single allowed token");
    int64_t forced = -1;
    check(g->try_get_forced_token(forced) == 1, "root state is forced");
    check(forced == find_token(*tiny.index, "{"), "forced token is '{'");

    auto g2 = ConstrainedGrammar::json_schema(tiny.index, schema);
    g2->accept_text("{");
    const uint32_t* m1 = g2->mask();
    check(count_mask_bits(*g2, m1) == 1, "state after '{' has a single allowed token");
    check(g2->try_get_forced_token(forced) == 1 && forced == find_token(*tiny.index, "\""),
          "forced token after '{' is the key quote");
    check(g2->forced_literal().empty(), "no literal suffix for an ambiguous (key) state");

    auto g3 = ConstrainedGrammar::json_schema(tiny.index, schema);
    g3->accept_text("{\"a\": 1}");
    check(g3->can_finish(), "complete instance can finish");
    const uint32_t* m2 = g3->mask();
    check(count_mask_bits(*g3, m2) == 1 && mask_allows(*g3, m2, tiny.eos),
          "only EOS remains after a complete instance");
    check(g3->try_get_forced_token(forced) == -1, "EOS-only state reports a dead end (no forced content token)");

    // A committed structural position exposes a deterministic literal.
    auto g4 = ConstrainedGrammar::json_schema(tiny.index, schema);
    g4->accept_text("{\"a\"");
    check(g4->forced_literal() == ":", "colon is the deterministic literal after a closed key");
}

void test_logits_masking(const SynthVocab& tiny) {
    std::printf("host logits masking + masked sampling\n");
    const int V = tiny.index->vocab_size;
    std::vector<uint32_t> mask(static_cast<size_t>(tiny.index->mask_words()), 0u);
    mask[0] |= 1u << 1;  // allow only token 1
    std::vector<float> logits(static_cast<size_t>(V), 3.0f);
    apply_bitmask_to_logits(logits.data(), V, mask.data());
    check(std::isinf(logits[0]) && logits[0] < 0.0f, "disallowed logit becomes -inf");
    check(logits[1] == 3.0f, "allowed logit untouched");
    uint64_t rng = 7;
    check(sample_masked_token(logits.data(), V, mask.data(), 0.0f, 1.0f, 0, rng) == 1,
          "greedy masked sampler picks the only allowed token");
    std::vector<float> unconstrained(static_cast<size_t>(V), 0.0f);
    unconstrained[4] = 9.0f;
    apply_bitmask_to_logits(unconstrained.data(), V, nullptr);
    check(unconstrained[4] == 9.0f, "null mask is a no-op");
}

void test_benchmark(const SynthVocab& v) {
    std::printf("microbenchmark: 248,320-token bitmask\n");
    std::vector<float> logits(static_cast<size_t>(v.index->vocab_size), 0.0f);
    std::vector<uint32_t> mask(static_cast<size_t>(v.index->mask_words()), 0u);

    // Phase 1: a fresh nested-schema rollout. Almost every step lands on a state
    // that has never been seen, so this measures the worst case (full computation).
    {
        auto g = ConstrainedGrammar::json_schema(v.index, nested_schema());
        const std::string expected =
            "{\"active\": true, \"age\": 36, \"color\": \"green\", \"meta\": {\"flag\": false, \"score\": 1.5}, "
            "\"name\": \"ada\", \"tags\": [\"x\", \"y\"]}";
        size_t pos = 0;
        int steps = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (pos < expected.size() && steps < 512) {
            g->fill_mask(mask.data());
            const std::string_view rest = std::string_view(expected).substr(pos, 64);
            int64_t want = -1;
            for (size_t k = rest.size(); k > 0; --k) {
                const int64_t id = find_token(*v.index, rest.substr(0, k));
                if (id >= 0) { want = id; break; }
            }
            if (want < 0) break;
            std::fill(logits.begin(), logits.end(), 0.0f);
            logits[static_cast<size_t>(want)] = 10.0f;
            uint64_t rng = 1;
            const int64_t picked = sample_masked_token(logits.data(), v.index->vocab_size, mask.data(),
                                                       0.0f, 1.0f, 0, rng);
            if (picked != want) break;
            g->accept_token(picked);
            pos += v.index->token_bytes[static_cast<size_t>(picked)].size();
            ++steps;
        }
        const double total_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        const auto st = g->stats();
        std::printf("       fresh rollout: %d steps, %.2f us/token (%.2f us cached hit, %.2f us full "
                    "computation), %llu hits / %llu misses\n",
                    steps, steps > 0 ? total_us / steps : 0.0,
                    st.mask_hits ? st.hit_us / static_cast<double>(st.mask_hits) : 0.0,
                    st.mask_misses ? st.miss_us / static_cast<double>(st.mask_misses) : 0.0,
                    static_cast<unsigned long long>(st.mask_hits),
                    static_cast<unsigned long long>(st.mask_misses));
        check(steps > 20, "benchmark emitted enough tokens");
        check(steps == 0 || total_us / steps < 2000.0,
              "full mask computation stays within the documented per-state budget");
    }

    // Phase 2: steady state. A long string value with a fixed schema state, which is
    // what the decode loop actually does between rare grammar-state changes.
    {
        auto g = ConstrainedGrammar::json_schema(v.index, nested_schema());
        g->accept_text("{\"name\": \"");
        const uint32_t* word = find_token(*v.index, "ada") >= 0 ? nullptr : nullptr;
        (void)word;
        const int64_t tok = find_token(*v.index, "ada") >= 0 ? find_token(*v.index, "ada")
                                                            : find_token(*v.index, "x");
        const auto t0 = std::chrono::steady_clock::now();
        const int kSteps = 2000;
        for (int i = 0; i < kSteps; ++i) {
            g->fill_mask(mask.data());
            if (i == 0) check(mask_allows(*g, mask.data(), tok), "steady-state mask allows a plain token");
        }
        const double total_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        const double per_step = total_us / kSteps;
        const auto st = g->stats();
        std::printf("       steady state: %d steps, %.2f us/token (%.2f us cached hit), %.1f KiB mask, "
                    "%llu hits / %llu misses\n",
                    kSteps, per_step, st.mask_hits ? st.hit_us / static_cast<double>(st.mask_hits) : 0.0,
                    static_cast<double>(v.index->mask_bytes()) / 1024.0,
                    static_cast<unsigned long long>(st.mask_hits),
                    static_cast<unsigned long long>(st.mask_misses));
        check(per_step < 100.0, "steady-state mask cost stays below 100 us/token");
        check(st.mask_misses <= 2, "steady state is served from the memo table");
    }
}

}  // namespace

int main() {
    std::printf("== poly constrained grammar ==\n");
    const SynthVocab vocab = make_synth_vocab();
    std::printf("vocab: %d tokens (%zu plain, %zu numeric, %zu ws, %zu simulated), %d words/mask, %zu KiB\n",
                vocab.index->vocab_size, vocab.index->plain_tokens.size(), vocab.index->num_tokens.size(),
                vocab.index->ws_tokens.size(), vocab.index->sim_tokens.size(),
                vocab.index->mask_words(), vocab.index->mask_bytes() / 1024);
    SynthVocab tiny = make_tiny_vocab({"{", "\"", ":", "a", "}", "1"});

    test_toggles_and_response_format();
    test_json_object_accept_reject(vocab);
    test_json_object_rollout(vocab);
    test_json_schema_rollout(vocab);
    test_schema_anyof(vocab);
    test_xml_tool_grammar(vocab);
    test_xml_tool_grammar_thinking(vocab);
    test_forced_tokens(tiny);
    test_logits_masking(tiny);
    test_benchmark(vocab);

    // Regression: single remaining property key must not alias str_chars=0 with str_chars=len(key)
    // in the mask cache (would emit "okok" instead of closing with '"').
    {
        SynthVocab okv = make_tiny_vocab({"{", "\"", ":", ",", "}", "name", "nefon", "version", "5", "ok", "true"});
        const nlohmann::json ok_schema = {
            {"type", "object"},
            {"properties", {
                {"name", {{"type", "string"}}},
                {"version", {{"type", "integer"}}},
                {"ok", {{"type", "boolean"}}}
            }},
            {"required", nlohmann::json::array({"name", "version", "ok"})},
            {"additionalProperties", false}
        };
        auto g = hf::ConstrainedGrammar::json_schema(okv.index, ok_schema);
        check(g->accept_text("{\"name\":\"nefon\",\"version\":5,\""), "ok_key: prefix accepted");
        const int32_t ok_id = okv.index->token_lookup.at("ok");
        const int32_t q_id  = okv.index->token_lookup.at("\"");
        const uint32_t* m0 = g->mask();
        check(((m0[ok_id >> 5] >> (ok_id & 31)) & 1u) == 1u, "ok_key: 'ok' allowed at str_chars=0");
        check(((m0[q_id >> 5] >> (q_id & 31)) & 1u) == 0u, "ok_key: '\"' blocked at str_chars=0");
        check(g->accept_token(ok_id), "ok_key: 'ok' accepted");
        const uint32_t* m1 = g->mask();
        check(((m1[ok_id >> 5] >> (ok_id & 31)) & 1u) == 0u, "ok_key: 'ok' blocked at str_chars=2 (no cache alias)");
        check(((m1[q_id >> 5] >> (q_id & 31)) & 1u) == 1u, "ok_key: '\"' allowed at str_chars=2");
        check(g->accept_token(q_id), "ok_key: closing quote accepted");
        check(g->accept_text(":true}"), "ok_key: ':true}' accepted");
        check(g->can_finish(), "ok_key: schema complete");

        // Speculative draft preview: returns exact valid prefix + per-position masks without mutating state
        auto g_spec = hf::ConstrainedGrammar::json_object(okv.index);
        const int32_t lb_id   = okv.index->token_lookup.at("{");
        const int32_t col_id  = okv.index->token_lookup.at(":");
        const int32_t five_id = okv.index->token_lookup.at("5");
        const int32_t rb_id   = okv.index->token_lookup.at("}");
        const int32_t name_id = okv.index->token_lookup.at("name");
        const int32_t drafts[] = {lb_id, q_id, name_id, q_id, col_id, rb_id}; // rb_id invalid where value expected!
        const int mw = g_spec->mask_words();
        std::vector<uint32_t> masks(static_cast<size_t>(7 * mw), 0u);
        const int vk = g_spec->preview_draft_prefix(drafts, 6, masks.data(), 6);
        check(vk == 5, "preview_draft_prefix stops cleanly before invalid '}' after ':'");
        check(!g_spec->failed() && !g_spec->finished(), "preview_draft_prefix leaves live grammar state untouched");
        check(mask_allows(*g_spec, masks.data() + 0 * mw, lb_id), "preview mask[0] allows '{'");
        check(mask_allows(*g_spec, masks.data() + 5 * mw, five_id) && !mask_allows(*g_spec, masks.data() + 5 * mw, rb_id),
              "preview mask[5] allows '5' and blocks '}'");
        // Live grammar must still accept from root '{' identically!
        check(g_spec->accept_token(lb_id), "live grammar accepts '{' after preview");
        check(g_spec->accept_text("\"name\":5}"), "live grammar completes after preview");
        check(g_spec->can_finish(), "live grammar can finish after preview");
    }

    std::printf("== poly constrained grammar: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
