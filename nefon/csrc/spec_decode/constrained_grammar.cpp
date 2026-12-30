#include "constrained_grammar.hpp"

#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace hf {
namespace {

using SteadyClock = std::chrono::steady_clock;

inline double us_since(SteadyClock::time_point t0) {
    return std::chrono::duration<double, std::micro>(SteadyClock::now() - t0).count();
}

constexpr int kMaxDepth   = 12;    // JSON nesting depth tracked by the automaton
constexpr int kMaxProps   = 64;    // property / enum / tool candidate bitmask width
constexpr int kSimMaxLen  = 32;    // longest token that is byte-simulated
constexpr int kCacheEntries = 64;  // memoized state masks per grammar

// ---------------------------------------------------------------------------
// Token byte classification
// ---------------------------------------------------------------------------

inline bool is_ws_byte(uint8_t b) {
    return b == ' ' || b == '\n' || b == '\r' || b == '\t';
}

inline bool is_num_byte(uint8_t b) {
    return (b >= '0' && b <= '9') || b == '-' || b == '+' || b == '.' || b == 'e' || b == 'E';
}

// True for a byte that may appear literally inside a JSON string.
inline bool is_plain_byte(uint8_t b) {
    return b >= 0x20 && b != '"' && b != '\\';
}

// Structure-bearing byte: a token containing one of these cannot be treated as
// pure string content and must be checked byte-by-byte outside strings.
inline bool is_structural_byte(uint8_t b) {
    switch (b) {
        case '{': case '}': case '[': case ']': case ':': case ',':
        case '<': case '>': case '/': case '=': case '"': case '\\':
        case '.': case '-': case '+': case 'e': case 'E':
            return true;
        default:
            return b >= '0' && b <= '9';
    }
}

// Strict RFC 3629 UTF-8 validation; `out_chars` receives the code point count.
bool utf8_valid(std::string_view s, size_t& out_chars) {
    out_chars = 0;
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        size_t need = 0;
        uint32_t cp = 0;
        if (c < 0x80) { ++i; ++out_chars; continue; }
        if ((c & 0xE0) == 0xC0) { need = 1; cp = c & 0x1F; }
        else if ((c & 0xF0) == 0xE0) { need = 2; cp = c & 0x0F; }
        else if ((c & 0xF8) == 0xF0) { need = 3; cp = c & 0x07; }
        else return false;
        if (i + need >= s.size()) return false;
        for (size_t k = 1; k <= need; ++k) {
            const uint8_t cc = static_cast<uint8_t>(s[i + k]);
            if ((cc & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if ((need == 1 && cp < 0x80) || (need == 2 && cp < 0x800) || (need == 3 && cp < 0x10000) ||
            (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
            return false;
        }
        i += need + 1;
        ++out_chars;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Compiled schema
// ---------------------------------------------------------------------------

enum class NType : uint8_t { Any, Object, Array, String, Integer, Number, Boolean, Null };

struct Prop {
    std::string name;
    int32_t node = -1;
    bool required = false;
};

struct Node {
    NType type = NType::Any;
    std::vector<int32_t> any_of;
    std::vector<Prop> props;
    bool additional = true;
    int32_t additional_node = -1;
    int32_t items = -1;
    std::vector<std::string> enum_values;
    int32_t min_len = -1;
    int32_t max_len = -1;
};

enum class GrammarKind : uint8_t { JsonObject, JsonSchema, XmlTools };

struct XmlParam {
    std::string name;
    int32_t node = -1;
    bool required = false;
};

struct XmlTool {
    std::string name;
    std::vector<XmlParam> params;
};

struct Spec {
    GrammarKind kind = GrammarKind::JsonObject;
    std::vector<Node> nodes;
    int32_t root = -1;
    int32_t any_node = -1;
    std::vector<XmlTool> tools;
    bool allow_think = false;
    bool require_tool_call = false;
    int forced_tool = -1;
};

int32_t compile_schema(const nlohmann::json& schema, Spec& spec, int depth);

NType ntype_from_name(std::string_view name) {
    if (name == "object") return NType::Object;
    if (name == "array") return NType::Array;
    if (name == "string") return NType::String;
    if (name == "integer") return NType::Integer;
    if (name == "number") return NType::Number;
    if (name == "boolean") return NType::Boolean;
    if (name == "null") return NType::Null;
    return NType::Any;
}

int32_t add_node(Spec& spec, Node node) {
    spec.nodes.push_back(std::move(node));
    return static_cast<int32_t>(spec.nodes.size() - 1);
}

// Merge an `allOf` list into a single object node (properties/required union).
void merge_all_of(const nlohmann::json& schema, nlohmann::json& merged) {
    merged = schema;
    merged.erase("allOf");
    if (!schema.contains("allOf") || !schema["allOf"].is_array()) return;
    nlohmann::json props = merged.value("properties", nlohmann::json::object());
    std::vector<std::string> required;
    if (merged.contains("required") && merged["required"].is_array()) {
        for (const auto& r : merged["required"]) {
            if (r.is_string()) required.push_back(r.get<std::string>());
        }
    }
    bool additional = merged.value("additionalProperties", true);
    for (const auto& part : schema["allOf"]) {
        if (!part.is_object()) continue;
        if (part.contains("properties") && part["properties"].is_object()) {
            for (auto it = part["properties"].begin(); it != part["properties"].end(); ++it) {
                props[it.key()] = it.value();
            }
        }
        if (part.contains("required") && part["required"].is_array()) {
            for (const auto& r : part["required"]) {
                if (r.is_string()) {
                    const std::string name = r.get<std::string>();
                    if (std::find(required.begin(), required.end(), name) == required.end()) {
                        required.push_back(name);
                    }
                }
            }
        }
        if (part.contains("additionalProperties")) {
            additional = part.value("additionalProperties", additional);
        }
    }
    merged["properties"] = props;
    if (!required.empty()) {
        nlohmann::json req = nlohmann::json::array();
        for (const auto& r : required) req.push_back(r);
        merged["required"] = req;
    }
    merged["additionalProperties"] = additional;
}

int32_t compile_schema(const nlohmann::json& schema_in, Spec& spec, int depth) {
    if (depth > 24) return spec.any_node;
    nlohmann::json merged;
    nlohmann::json schema = schema_in;
    if (schema.is_boolean()) return spec.any_node;  // `true`/`false` -> anything
    if (!schema.is_object()) return spec.any_node;
    if (schema.contains("allOf") && schema["allOf"].is_array()) {
        merge_all_of(schema, merged);
        schema = std::move(merged);
    }

    for (const char* key : {"anyOf", "oneOf"}) {
        if (schema.contains(key) && schema[key].is_array() && !schema[key].empty()) {
            Node node;
            node.type = NType::Any;
            const int32_t idx = add_node(spec, std::move(node));
            std::vector<int32_t> alts;
            for (const auto& alt : schema[key]) alts.push_back(compile_schema(alt, spec, depth + 1));
            spec.nodes[idx].any_of = std::move(alts);
            return idx;
        }
    }

    // String enums are enforced; numeric enums are ignored for masking purposes.
    if (schema.contains("enum") && schema["enum"].is_array() && !schema["enum"].empty()) {
        bool all_strings = true;
        for (const auto& v : schema["enum"]) {
            if (!v.is_string()) { all_strings = false; break; }
        }
        if (all_strings) {
            Node node;
            node.type = NType::String;
            for (const auto& v : schema["enum"]) node.enum_values.push_back(v.get<std::string>());
            if (schema.contains("minLength") && schema["minLength"].is_number_integer()) {
                node.min_len = schema["minLength"].get<int>();
            }
            if (schema.contains("maxLength") && schema["maxLength"].is_number_integer()) {
                node.max_len = schema["maxLength"].get<int>();
            }
            return add_node(spec, std::move(node));
        }
    }

    NType type = NType::Any;
    if (schema.contains("type")) {
        if (schema["type"].is_string()) {
            type = ntype_from_name(schema["type"].get<std::string>());
        } else if (schema["type"].is_array()) {
            Node node;
            node.type = NType::Any;
            const int32_t idx = add_node(spec, std::move(node));
            std::vector<int32_t> alts;
            for (const auto& t : schema["type"]) {
                if (!t.is_string()) continue;
                nlohmann::json alt = schema;
                alt["type"] = t;
                alt.erase("anyOf");
                alts.push_back(compile_schema(alt, spec, depth + 1));
            }
            if (alts.empty()) return spec.any_node;
            spec.nodes[idx].any_of = std::move(alts);
            return idx;
        }
    } else if (schema.contains("properties") || schema.contains("required")) {
        type = NType::Object;
    } else if (schema.contains("items")) {
        type = NType::Array;
    }

    Node node;
    node.type = type;
    const int32_t idx = add_node(spec, std::move(node));

    switch (type) {
        case NType::Object: {
            if (schema.contains("additionalProperties")) {
                const auto& ap = schema["additionalProperties"];
                if (ap.is_boolean()) {
                    spec.nodes[idx].additional = ap.get<bool>();
                } else if (ap.is_object()) {
                    spec.nodes[idx].additional = true;
                    spec.nodes[idx].additional_node = compile_schema(ap, spec, depth + 1);
                }
            }
            std::vector<std::string> required;
            if (schema.contains("required") && schema["required"].is_array()) {
                for (const auto& r : schema["required"]) {
                    if (r.is_string()) required.push_back(r.get<std::string>());
                }
            }
            if (schema.contains("properties") && schema["properties"].is_object()) {
                for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
                    Prop p;
                    p.name = it.key();
                    p.node = compile_schema(it.value(), spec, depth + 1);
                    p.required = std::find(required.begin(), required.end(), p.name) != required.end();
                    spec.nodes[idx].props.push_back(std::move(p));
                }
            }
            break;
        }
        case NType::Array: {
            if (schema.contains("items")) {
                const auto& items = schema["items"];
                if (items.is_array()) {
                    Node any;
                    any.type = NType::Any;
                    const int32_t union_idx = add_node(spec, std::move(any));
                    for (const auto& it : items) {
                        spec.nodes[union_idx].any_of.push_back(compile_schema(it, spec, depth + 1));
                    }
                    spec.nodes[idx].items = union_idx;
                } else {
                    spec.nodes[idx].items = compile_schema(items, spec, depth + 1);
                }
            }
            break;
        }
        case NType::String: {
            if (schema.contains("minLength") && schema["minLength"].is_number_integer()) {
                spec.nodes[idx].min_len = schema["minLength"].get<int>();
            }
            if (schema.contains("maxLength") && schema["maxLength"].is_number_integer()) {
                spec.nodes[idx].max_len = schema["maxLength"].get<int>();
            }
            break;
        }
        default:
            break;
    }
    return idx;
}

// ---------------------------------------------------------------------------
// Automaton state
// ---------------------------------------------------------------------------

enum class Phase : uint8_t {
    Dead = 0,
    Value,
    ObjKeyOrEnd,
    ObjKeyAfterComma,
    ObjKey,
    Colon,
    AfterValue,
    ArrayStart,
    StrBody,
    Escape,
    Unicode,
    Number,
    Literal,
    Done,
    // Qwen4 XML tool calls
    XmlStart,
    LitRoot,
    CallBody,
    LitFunction,
    FuncName,
    ParamOrEnd,
    LitParamOrFunc,
    ParamName,
    ValueStart,
    XmlStrValue,
    ParamEnd,
    LitParamClose,
    CallClose,
    LitToolClose,
    ThinkBody,
};

struct Frame {
    int32_t node = -1;
    uint8_t kind = 0;      // 0 = object, 1 = array
    uint64_t emitted = 0;  // object: property bitmask
    uint32_t count = 0;    // array: element count
};

struct State {
    Phase phase = Phase::Value;
    uint8_t depth = 0;
    uint8_t resume = 0;     // 0 = top level, 1 = XML parameter value
    uint8_t num_state = 0;  // 0 = integer part, 1 = fraction, 2 = exponent
    uint8_t num_flags = 0;  // bit0 leading zero, bit1 exponent sign, bit2 integer-only
    uint8_t num_digits = 0;
    uint8_t frac_digits = 0;
    uint8_t exp_digits = 0;
    uint8_t hex_have = 0;
    uint8_t sub = 0;        // literal / choice discriminator
    uint8_t think_pos = 0;  // rolling "</think>" matcher
    uint8_t key_extra = 0;  // free-form key (additionalProperties)
    uint8_t think_done = 0;
    uint16_t lit_pos = 0;
    uint16_t str_chars = 0;
    uint16_t name_len = 0;
    uint32_t xml_tool = 0;
    uint32_t xml_param = 0;
    uint32_t calls_done = 0;
    uint64_t key_cand = 0;
    uint64_t enum_cand = 0;
    uint64_t tool_cand = 0;
    uint64_t param_cand = 0;
    uint64_t params_emitted = 0;
    int32_t node = -1;
    int32_t cur_prop = -1;
    Frame frames[kMaxDepth];
};

constexpr std::string_view kToolCallOpen  = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";
constexpr std::string_view kFunctionOpen  = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParamOpen     = "<parameter=";
constexpr std::string_view kParamClose    = "</parameter>";
constexpr std::string_view kThinkOpen     = "<" "think" ">";
constexpr std::string_view kThinkClose    = "<" "/think" ">";

inline bool bit_has(uint64_t mask, int i) { return ((mask >> i) & 1ull) != 0ull; }

uint64_t remaining_props_mask(const Node& node, uint64_t emitted) {
    uint64_t mask = 0;
    for (size_t i = 0; i < node.props.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (!bit_has(emitted, static_cast<int>(i))) mask |= (1ull << i);
    }
    return mask;
}

bool all_required_emitted(const Node& node, uint64_t emitted) {
    for (size_t i = 0; i < node.props.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (node.props[i].required && !bit_has(emitted, static_cast<int>(i))) return false;
    }
    return true;
}

bool function_closable(const Spec& spec, const State& s);
bool number_step(State& s, uint8_t b);

bool any_prop_left(const Node& node, uint64_t emitted) {
    // additionalProperties keeps the object open even when every declared
    // property has already been emitted.
    return node.additional || remaining_props_mask(node, emitted) != 0;
}

// ---------------------------------------------------------------------------
// Byte-level transition
// ---------------------------------------------------------------------------

struct Ctx {
    const Spec& spec;
};

inline bool lit_match(State& s, std::string_view lit, uint8_t b, Phase next) {
    if (s.lit_pos < lit.size() && static_cast<char>(b) == lit[s.lit_pos]) {
        ++s.lit_pos;
        if (s.lit_pos >= lit.size()) {
            s.phase = next;
            s.lit_pos = 0;
        }
        return true;
    }
    return false;
}

void value_complete(State& s) {
    if (s.depth > 0) {
        s.phase = Phase::AfterValue;
    } else if (s.resume == 1) {
        s.resume = 0;
        s.phase = Phase::ParamEnd;
    } else {
        s.phase = Phase::Done;
    }
}

void close_container(State& s) {
    if (s.depth > 0) --s.depth;
    s.node = -1;
    s.cur_prop = -1;
    value_complete(s);
}

bool start_value(const Ctx& cx, State& s, uint8_t b) {
    const Node& node = cx.spec.nodes[s.node < 0 ? cx.spec.root : s.node];
    switch (node.type) {
        case NType::Object: {
            if (b != '{' || s.depth >= kMaxDepth) return false;
            s.frames[s.depth] = Frame{};
            s.frames[s.depth].node = s.node;
            s.frames[s.depth].kind = 0;
            ++s.depth;
            s.key_cand = remaining_props_mask(node, 0);
            s.key_extra = (s.key_cand == 0 && node.additional) ? 1 : 0;
            s.str_chars = 0;
            s.phase = Phase::ObjKeyOrEnd;
            return true;
        }
        case NType::Array: {
            if (b != '[' || s.depth >= kMaxDepth) return false;
            s.frames[s.depth] = Frame{};
            s.frames[s.depth].node = s.node;
            s.frames[s.depth].kind = 1;
            ++s.depth;
            s.phase = Phase::ArrayStart;
            return true;
        }
        case NType::String: {
            if (b != '"') return false;
            s.str_chars = 0;
            s.enum_cand = 0;
            if (!node.enum_values.empty()) {
                for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                    s.enum_cand |= (1ull << i);
                }
            }
            s.phase = Phase::StrBody;
            return true;
        }
        case NType::Integer:
        case NType::Number: {
            if (!((b >= '0' && b <= '9') || b == '-')) return false;
            s.num_state = 0;
            s.num_digits = 0;
            s.frac_digits = 0;
            s.exp_digits = 0;
            s.num_flags = (node.type == NType::Integer) ? 4u : 0u;
            s.phase = Phase::Number;
            return number_step(s, b);  // the first digit/sign belongs to the number
        }
        case NType::Boolean:
            if (b == 't') { s.sub = 0; s.lit_pos = 1; s.phase = Phase::Literal; return true; }
            if (b == 'f') { s.sub = 1; s.lit_pos = 1; s.phase = Phase::Literal; return true; }
            return false;
        case NType::Null:
            if (b == 'n') { s.sub = 2; s.lit_pos = 1; s.phase = Phase::Literal; return true; }
            return false;
        case NType::Any:
        default:
            return false;
    }
}

bool start_value_any(const Ctx& cx, State& s, uint8_t b) {
    // Unconstrained JSON value: the current node stays in place as the value schema.
    if (b == '{') {
        if (s.depth >= kMaxDepth) return false;
        s.frames[s.depth] = Frame{};
        s.frames[s.depth].node = s.node;
        s.frames[s.depth].kind = 0;
        ++s.depth;
        s.key_cand = 0;
        s.key_extra = 1;  // any key
        s.str_chars = 0;
        s.phase = Phase::ObjKeyOrEnd;
        return true;
    }
    if (b == '[') {
        if (s.depth >= kMaxDepth) return false;
        s.frames[s.depth] = Frame{};
        s.frames[s.depth].node = s.node;
        s.frames[s.depth].kind = 1;
        ++s.depth;
        s.phase = Phase::ArrayStart;
        return true;
    }
    if (b == '"') {
        s.str_chars = 0;
        s.enum_cand = 0;
        s.phase = Phase::StrBody;
        return true;
    }
    if (b == 't') { s.sub = 0; s.lit_pos = 1; s.phase = Phase::Literal; return true; }
    if (b == 'f') { s.sub = 1; s.lit_pos = 1; s.phase = Phase::Literal; return true; }
    if (b == 'n') { s.sub = 2; s.lit_pos = 1; s.phase = Phase::Literal; return true; }
    if ((b >= '0' && b <= '9') || b == '-') {
        s.num_state = 0;
        s.num_digits = 0;
        s.frac_digits = 0;
        s.exp_digits = 0;
        s.num_flags = 0;
        s.phase = Phase::Number;
        return number_step(s, b);
    }
    (void)cx;
    return false;
}

bool enum_step(const Node& node, State& s, uint8_t b) {
    // Every surviving candidate shares the prefix consumed so far.
    uint64_t keep = 0;
    for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (!bit_has(s.enum_cand, static_cast<int>(i))) continue;
        const std::string& v = node.enum_values[i];
        if (v.size() > s.str_chars && static_cast<uint8_t>(v[s.str_chars]) == b) keep |= (1ull << i);
    }
    if (keep == 0) return false;
    s.enum_cand = keep;
    ++s.str_chars;
    return true;
}

bool enum_closable(const Node& node, const State& s) {
    for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (!bit_has(s.enum_cand, static_cast<int>(i))) continue;
        if (node.enum_values[i].size() == s.str_chars) return true;
    }
    return false;
}

bool key_step(const Ctx& cx, State& s, uint8_t b) {
    const Node& node = cx.spec.nodes[s.frames[s.depth - 1].node];
    if (s.key_extra) {
        if (!is_plain_byte(b)) return false;
        ++s.str_chars;
        return true;
    }
    uint64_t keep = 0;
    for (size_t i = 0; i < node.props.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (!bit_has(s.key_cand, static_cast<int>(i))) continue;
        const std::string& name = node.props[i].name;
        if (name.size() > s.str_chars && static_cast<uint8_t>(name[s.str_chars]) == b) keep |= (1ull << i);
    }
    if (keep == 0) {
        if (!node.additional || !is_plain_byte(b)) return false;
        s.key_extra = 1;
        s.key_cand = 0;
        ++s.str_chars;
        return true;
    }
    s.key_cand = keep;
    ++s.str_chars;
    return true;
}

bool key_close(const Ctx& cx, State& s) {
    const Node& node = cx.spec.nodes[s.frames[s.depth - 1].node];
    if (s.key_extra) {
        s.cur_prop = -1;
        s.node = node.additional_node >= 0 ? node.additional_node : cx.spec.any_node;
        s.phase = Phase::Colon;
        return true;
    }
    int chosen = -1;
    for (size_t i = 0; i < node.props.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (!bit_has(s.key_cand, static_cast<int>(i))) continue;
        if (node.props[i].name.size() == s.str_chars) {
            if (chosen >= 0) return false;  // ambiguous prefix
            chosen = static_cast<int>(i);
        }
    }
    if (chosen < 0) return false;
    s.cur_prop = chosen;
    s.node = node.props[chosen].node;
    s.frames[s.depth - 1].emitted |= (1ull << chosen);
    s.phase = Phase::Colon;
    return true;
}

bool number_step(State& s, uint8_t b) {
    const bool int_only = (s.num_flags & 4u) != 0u;
    if (b == '-' || b == '+') {
        if (b == '-' && s.num_state == 0) {
            if (s.num_digits != 0 || (s.num_flags & 8u) != 0u) return false;
            s.num_flags |= 8u;
            return true;
        }
        // Exponent sign: at most one, immediately after 'e'/'E'.
        if (s.num_state != 2 || s.exp_digits != 0 || (s.num_flags & 2u) == 0u) return false;
        s.num_flags &= static_cast<uint8_t>(~2u);
        return true;
    }
    if (b >= '0' && b <= '9') {
        if (s.num_state == 0) {
            if (s.num_digits == 0 && b == '0') {
                s.num_flags |= 1u;
            } else if ((s.num_flags & 1u) != 0u) {
                return false;  // leading zero: "01" is not a JSON number
            }
            ++s.num_digits;
        } else if (s.num_state == 1) {
            ++s.frac_digits;
        } else {
            ++s.exp_digits;
        }
        return true;
    }
    if (b == '.') {
        if (int_only || s.num_state != 0 || s.num_digits == 0) return false;
        s.num_state = 1;
        return true;
    }
    if (b == 'e' || b == 'E') {
        if (int_only || s.num_state == 2 || s.num_digits == 0) return false;
        if (s.num_state == 1 && s.frac_digits == 0) return false;
        s.num_state = 2;
        s.exp_digits = 0;
        s.num_flags |= 2u;  // an exponent may start with '+'/'-'
        return true;
    }
    return false;
}

bool number_complete(const State& s) {
    if (s.num_digits == 0) return false;
    if (s.num_state == 1 && s.frac_digits == 0) return false;
    if (s.num_state == 2 && s.exp_digits == 0) return false;
    return true;
}

// Byte transition. `s` is modified; callers snapshot/roll back on failure.
bool step(const Ctx& cx, State& s, uint8_t b) {
    for (int guard = 0; guard < 6; ++guard) {
        switch (s.phase) {
            case Phase::Dead:
                return false;

            case Phase::Done:
                return is_ws_byte(b);

            case Phase::Value: {
                if (is_ws_byte(b)) return true;
                if (s.node < 0) s.node = cx.spec.root;
                const Node& node = cx.spec.nodes[s.node];
                if (!node.any_of.empty()) {
                    for (int32_t alt : node.any_of) {
                        State t = s;
                        t.node = alt;
                        if (start_value(cx, t, b)) { s = t; return true; }
                    }
                    return false;
                }
                if (node.type == NType::String && !node.enum_values.empty()) {
                    if (b != '"') return false;
                    s.str_chars = 0;
                    s.enum_cand = 0;
                    for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                        s.enum_cand |= (1ull << i);
                    }
                    s.phase = Phase::StrBody;
                    return true;
                }
                if (node.type == NType::Any) return start_value_any(cx, s, b);
                if (!start_value(cx, s, b)) return false;
                return true;  // every value start consumes this byte
            }

            case Phase::ObjKeyOrEnd: {
                if (is_ws_byte(b)) return true;
                const Node& node = cx.spec.nodes[s.frames[s.depth - 1].node];
                if (b == '}') {
                    if (!all_required_emitted(node, s.frames[s.depth - 1].emitted)) return false;
                    close_container(s);
                    return true;
                }
                if (b == '"') {
                    s.key_cand = remaining_props_mask(node, s.frames[s.depth - 1].emitted);
                    s.key_extra = (s.key_cand == 0 && node.additional) ? 1 : 0;
                    s.str_chars = 0;
                    s.phase = Phase::ObjKey;
                    return true;
                }
                return false;
            }

            case Phase::ObjKeyAfterComma: {
                // After a comma only another key may follow: '}' is still illegal.
                if (is_ws_byte(b)) return true;
                if (b != '"') return false;
                s.str_chars = 0;
                s.phase = Phase::ObjKey;
                return true;
            }

            case Phase::ObjKey:
                if (b == '"') return key_close(cx, s);
                return key_step(cx, s, b);

            case Phase::Colon: {
                if (is_ws_byte(b)) return true;
                if (b != ':') return false;
                if (s.node < 0) s.node = cx.spec.any_node;
                s.phase = Phase::Value;
                return true;
            }

            case Phase::AfterValue: {
                if (is_ws_byte(b)) return true;
                if (s.depth == 0) return false;
                Frame& f = s.frames[s.depth - 1];
                const Node& node = cx.spec.nodes[f.node];
                if (f.kind == 0) {
                    if (b == '}') {
                        if (!all_required_emitted(node, f.emitted)) return false;
                        close_container(s);
                        return true;
                    }
                    if (b == ',') {
                        if (!any_prop_left(node, f.emitted)) return false;
                        s.key_cand = remaining_props_mask(node, f.emitted);
                        s.key_extra = (s.key_cand == 0 && node.additional) ? 1 : 0;
                        s.str_chars = 0;
                        s.phase = Phase::ObjKeyAfterComma;
                        return true;
                    }
                    return false;
                }
                if (b == ']') {
                    close_container(s);
                    return true;
                }
                if (b == ',') {
                    ++f.count;
                    s.node = node.items >= 0 ? node.items : cx.spec.any_node;
                    s.phase = Phase::Value;
                    return true;
                }
                return false;
            }

            case Phase::ArrayStart: {
                if (is_ws_byte(b)) return true;
                if (b == ']') {
                    close_container(s);
                    return true;
                }
                const Node& node = cx.spec.nodes[s.frames[s.depth - 1].node];
                s.node = node.items >= 0 ? node.items : cx.spec.any_node;
                s.phase = Phase::Value;
                continue;
            }

            case Phase::StrBody: {
                const Node& node = cx.spec.nodes[s.node];
                if (b == '"') {
                    if (!node.enum_values.empty()) {
                        if (!enum_closable(node, s)) return false;
                        value_complete(s);
                        return true;
                    }
                    if (node.min_len >= 0 && static_cast<int32_t>(s.str_chars) < node.min_len) return false;
                    value_complete(s);
                    return true;
                }
                if (!node.enum_values.empty()) return enum_step(node, s, b);
                if (node.max_len >= 0 && static_cast<int32_t>(s.str_chars) >= node.max_len) return false;
                if (b == '\\') { s.phase = Phase::Escape; return true; }
                if (!is_plain_byte(b)) return false;  // control bytes must be escaped
                ++s.str_chars;
                return true;
            }

            case Phase::Escape: {
                if (b == 'u') { s.hex_have = 0; s.phase = Phase::Unicode; return true; }
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
                    s.phase = Phase::StrBody;
                    ++s.str_chars;
                    return true;
                }
                return false;
            }

            case Phase::Unicode: {
                const bool hex = (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
                if (!hex) return false;
                if (++s.hex_have >= 4) {
                    s.hex_have = 0;
                    s.phase = Phase::StrBody;
                    ++s.str_chars;
                }
                return true;
            }

            case Phase::Number: {
                if (number_step(s, b)) return true;
                if (!number_complete(s)) return false;
                value_complete(s);  // number ended: reprocess `b` in the enclosing context
                continue;
            }

            case Phase::Literal: {
                const std::string_view lit = (s.sub == 0) ? std::string_view("true")
                                            : (s.sub == 1) ? std::string_view("false")
                                                           : std::string_view("null");
                if (s.lit_pos < lit.size() && static_cast<char>(b) == lit[s.lit_pos]) {
                    if (++s.lit_pos >= lit.size()) {
                        s.lit_pos = 0;
                        value_complete(s);
                    }
                    return true;
                }
                return false;
            }

            // ---------------- Qwen4 XML tool calls ----------------
            case Phase::XmlStart: {
                if (is_ws_byte(b)) return true;
                if (b != '<') return false;
                s.sub = 2;  // undecided: <tool_call> vs  thinking
                s.lit_pos = 1;
                s.phase = Phase::LitRoot;
                return true;
            }

            case Phase::LitRoot: {
                if (s.sub == 2) {
                    // Both candidates start with "<t"; they diverge on the third byte.
                    if (s.lit_pos == 1) {
                        if (b != 't') return false;
                        s.lit_pos = 2;
                        return true;
                    }
                    if (s.lit_pos == 2) {
                        if (b == 'h' && cx.spec.allow_think && s.think_done == 0 && s.calls_done == 0) {
                            s.sub = 1;
                            s.lit_pos = 3;
                            return true;
                        }
                        if (b == 'o') { s.sub = 0; s.lit_pos = 3; return true; }
                        return false;
                    }
                    return false;
                }
                if (s.sub == 1) return lit_match(s, kThinkOpen, b, Phase::ThinkBody);
                return lit_match(s, kToolCallOpen, b, Phase::CallBody);
            }

            case Phase::ThinkBody: {
                // Free-form reasoning: any byte is legal until the closing tag.
                if (b == static_cast<uint8_t>(kThinkClose[0])) {
                    s.think_pos = 1;
                } else if (s.think_pos > 0 && s.think_pos < kThinkClose.size() &&
                           b == static_cast<uint8_t>(kThinkClose[s.think_pos])) {
                    ++s.think_pos;
                } else {
                    s.think_pos = 0;
                }
                if (s.think_pos >= kThinkClose.size()) {
                    s.think_pos = 0;
                    s.think_done = 1;
                    s.phase = Phase::XmlStart;
                }
                return true;
            }

            case Phase::CallBody: {
                if (is_ws_byte(b)) return true;
                if (b != '<') return false;
                s.lit_pos = 1;
                s.phase = Phase::LitFunction;
                return true;
            }

            case Phase::LitFunction:
                return lit_match(s, kFunctionOpen, b, Phase::FuncName);

            case Phase::FuncName: {
                const auto& tools = cx.spec.tools;
                if (b == '>') {
                    int chosen = -1;
                    for (size_t i = 0; i < tools.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                        if (!bit_has(s.tool_cand, static_cast<int>(i))) continue;
                        if (tools[i].name.size() != s.name_len) continue;
                        if (chosen >= 0) return false;
                        chosen = static_cast<int>(i);
                    }
                    if (chosen < 0) return false;
                    s.xml_tool = static_cast<uint32_t>(chosen);
                    s.params_emitted = 0;
                    s.param_cand = 0;
                    for (size_t i = 0; i < tools[chosen].params.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                        s.param_cand |= (1ull << i);
                    }
                    s.name_len = 0;
                    s.phase = Phase::ParamOrEnd;
                    return true;
                }
                uint64_t keep = 0;
                for (size_t i = 0; i < tools.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                    if (!bit_has(s.tool_cand, static_cast<int>(i))) continue;
                    const std::string& name = tools[i].name;
                    if (name.size() > s.name_len && static_cast<uint8_t>(name[s.name_len]) == b) {
                        keep |= (1ull << i);
                    }
                }
                if (keep == 0) return false;
                s.tool_cand = keep;
                ++s.name_len;
                return true;
            }

            case Phase::ParamOrEnd: {
                if (is_ws_byte(b)) return true;
                if (b != '<') return false;
                s.sub = 2;  // undecided: <parameter= vs </function>
                s.lit_pos = 1;
                s.phase = Phase::LitParamOrFunc;
                return true;
            }

            case Phase::LitParamOrFunc: {
                if (s.sub == 2) {
                    if (b == 'p' && s.param_cand != 0) { s.sub = 0; s.lit_pos = 2; return true; }
                    if (b == '/' && function_closable(cx.spec, s)) { s.sub = 1; s.lit_pos = 2; return true; }
                    return false;
                }
                if (s.sub == 1) return lit_match(s, kFunctionClose, b, Phase::CallClose);
                return lit_match(s, kParamOpen, b, Phase::ParamName);
            }

            case Phase::ParamName: {
                const auto& tool = cx.spec.tools[s.xml_tool];
                if (b == '>') {
                    int chosen = -1;
                    for (size_t i = 0; i < tool.params.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                        if (!bit_has(s.param_cand, static_cast<int>(i))) continue;
                        if (tool.params[i].name.size() != s.name_len) continue;
                        if (chosen >= 0) return false;
                        chosen = static_cast<int>(i);
                    }
                    if (chosen < 0) return false;
                    s.xml_param = static_cast<uint32_t>(chosen);
                    s.name_len = 0;
                    s.str_chars = 0;
                    s.phase = Phase::ValueStart;
                    return true;
                }
                uint64_t keep = 0;
                for (size_t i = 0; i < tool.params.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                    if (!bit_has(s.param_cand, static_cast<int>(i))) continue;
                    const std::string& name = tool.params[i].name;
                    if (name.size() > s.name_len && static_cast<uint8_t>(name[s.name_len]) == b) {
                        keep |= (1ull << i);
                    }
                }
                if (keep == 0) return false;
                s.param_cand = keep;
                ++s.name_len;
                return true;
            }

            case Phase::ValueStart: {
                if (is_ws_byte(b)) return true;
                const auto& tool = cx.spec.tools[s.xml_tool];
                const XmlParam& p = tool.params[s.xml_param];
                const int32_t pnode = p.node < 0 ? cx.spec.any_node : p.node;
                const Node& node = cx.spec.nodes[pnode];
                s.node = pnode;
                if (node.type == NType::String) {
                    s.str_chars = 0;
                    s.enum_cand = 0;
                    for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                        s.enum_cand |= (1ull << i);
                    }
                    s.phase = Phase::XmlStrValue;
                    continue;  // consume this byte as raw text
                }
                s.resume = 1;
                s.phase = Phase::Value;
                continue;
            }

            case Phase::XmlStrValue: {
                const Node& node = cx.spec.nodes[s.node];
                if (b == '\n') {
                    if (node.min_len >= 0 && static_cast<int32_t>(s.str_chars) < node.min_len) return false;
                    if (!node.enum_values.empty() && !enum_closable(node, s)) return false;
                    s.phase = Phase::ParamEnd;
                    return true;
                }
                if (!node.enum_values.empty()) return enum_step(node, s, b);
                if (node.max_len >= 0 && static_cast<int32_t>(s.str_chars) >= node.max_len) return false;
                if (b < 0x20 && b != '\t') return false;
                ++s.str_chars;
                return true;
            }

            case Phase::ParamEnd: {
                if (is_ws_byte(b)) return true;
                if (b != '<') return false;
                s.lit_pos = 1;
                s.phase = Phase::LitParamClose;
                return true;
            }

            case Phase::LitParamClose: {
                if (!lit_match(s, kParamClose, b, Phase::ParamOrEnd)) return false;
                if (s.phase == Phase::ParamOrEnd && s.xml_param < static_cast<uint32_t>(kMaxProps)) {
                    s.params_emitted |= (1ull << s.xml_param);
                    // Parameter names must follow the declared order; the prefix
                    // filter in ParamName narrowed the previous candidate set.
                    const auto& tool = cx.spec.tools[s.xml_tool];
                    uint64_t remaining = 0;
                    for (size_t i = s.xml_param + 1; i < tool.params.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                        remaining |= (1ull << i);
                    }
                    s.param_cand = remaining;
                }
                return true;
            }

            case Phase::CallClose: {
                if (is_ws_byte(b)) return true;
                if (b != '<') return false;
                s.lit_pos = 1;
                s.phase = Phase::LitToolClose;
                return true;
            }

            case Phase::LitToolClose: {
                if (!lit_match(s, kToolCallClose, b, Phase::XmlStart)) return false;
                if (s.phase == Phase::XmlStart) ++s.calls_done;
                return true;
            }
        }
    }
    return false;
}

bool function_closable(const Spec& spec, const State& s) {
    const auto& tool = spec.tools[s.xml_tool];
    for (size_t i = 0; i < tool.params.size() && i < static_cast<size_t>(kMaxProps); ++i) {
        if (tool.params[i].required && !bit_has(s.params_emitted, static_cast<int>(i))) return false;
    }
    return true;
}

bool state_can_finish(const Spec& spec, const State& s) {
    switch (s.phase) {
        case Phase::Done:
            return true;
        case Phase::XmlStart:
            return s.calls_done > 0 || !spec.require_tool_call;
        default:
            return false;
    }
}

bool state_allows_string_content(const Spec& spec, const State& s) {
    return s.phase == Phase::StrBody && s.node >= 0 && spec.nodes[s.node].enum_values.empty();
}

// True when the node admits a number at a value position.
bool node_allows_number(const Spec& spec, int32_t node_idx) {    if (node_idx < 0 || node_idx >= static_cast<int32_t>(spec.nodes.size())) return true;
    const Node& node = spec.nodes[node_idx];
    if (!node.any_of.empty()) {
        for (int32_t alt : node.any_of) {
            if (node_allows_number(spec, alt)) return true;
        }
        return false;
    }
    return node.type == NType::Any || node.type == NType::Number || node.type == NType::Integer;
}

// True when the node admits an unconstrained string at a value position.
bool node_allows_free_string(const Spec& spec, int32_t node_idx) {
    if (node_idx < 0 || node_idx >= static_cast<int32_t>(spec.nodes.size())) return true;
    const Node& node = spec.nodes[node_idx];
    if (!node.any_of.empty()) {
        for (int32_t alt : node.any_of) {
            if (node_allows_free_string(spec, alt)) return true;
        }
        return false;
    }
    if (node.type == NType::Any) return true;
    return node.type == NType::String && node.enum_values.empty() && node.max_len < 0;
}

// Deterministic literal continuation currently being matched (empty when the
// remainder is not yet fixed, e.g. `<t` may still become `<tool_call>` or a
// reasoning opener).
std::string_view literal_suffix(const State& s) {
    switch (s.phase) {
        case Phase::Colon:
            return ":";
        case Phase::LitFunction:
            return kFunctionOpen.substr(s.lit_pos);
        case Phase::LitParamClose:
            return kParamClose.substr(s.lit_pos);
        case Phase::LitToolClose:
            return kToolCallClose.substr(s.lit_pos);
        case Phase::LitRoot:
            if (s.sub == 0) return kToolCallOpen.substr(s.lit_pos);
            if (s.sub == 1) return kThinkOpen.substr(s.lit_pos);
            return {};
        case Phase::LitParamOrFunc:
            if (s.sub == 0) return kParamOpen.substr(s.lit_pos);
            if (s.sub == 1) return kFunctionClose.substr(s.lit_pos);
            return {};
        default:
            return {};
    }
}

bool state_allows_ws_bulk(const Spec& spec, const State& s) {
    (void)spec;
    switch (s.phase) {
        case Phase::Value:
        case Phase::ObjKeyOrEnd:
        case Phase::ObjKeyAfterComma:
        case Phase::Colon:
        case Phase::AfterValue:
        case Phase::ArrayStart:
        case Phase::Number:
        case Phase::Done:
        case Phase::XmlStart:
        case Phase::CallBody:
        case Phase::ParamOrEnd:
        case Phase::ValueStart:
        case Phase::ParamEnd:
        case Phase::CallClose:
            return true;
        default:
            return false;
    }
}

bool state_is_free_text(const Spec& spec, const State& s) {
    if (s.phase == Phase::ThinkBody) return true;
    // Raw <parameter> text without an enum: every byte except '\n' is legal.
    if (s.phase == Phase::XmlStrValue && s.node >= 0 && s.node < static_cast<int32_t>(spec.nodes.size()) &&
        spec.nodes[s.node].enum_values.empty()) {
        return true;
    }
    return false;
}

// Canonical signature over exactly the fields the allowed-token mask depends on.
uint64_t state_signature(const Spec& spec, const State& s) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    const Node* node = (s.node >= 0 && s.node < static_cast<int32_t>(spec.nodes.size())) ? &spec.nodes[s.node] : nullptr;
    uint32_t str_norm = 0;
    if ((s.phase == Phase::ObjKey && !s.key_extra) ||
        (s.phase == Phase::StrBody && node && !node->enum_values.empty()) ||
        (s.phase == Phase::XmlStrValue && node && !node->enum_values.empty())) {
        // Exact property key and enum prefix matching depend on the exact byte cursor;
        // clamping to 0 would alias `str_chars=0` with `str_chars=len(key)` in the mask cache.
        str_norm = s.str_chars;
    } else if (node) {
        int32_t cap = 0;
        if (node->max_len >= 0) cap = node->max_len;
        else if (node->min_len >= 0) cap = node->min_len;
        str_norm = std::min<uint32_t>(s.str_chars, static_cast<uint32_t>(cap));
    }
    mix(static_cast<uint64_t>(s.phase));
    mix(s.depth);
    mix(s.resume);
    mix(s.num_state);
    mix(s.num_flags);
    mix(s.num_digits ? 1u : 0u);
    mix(s.frac_digits ? 1u : 0u);
    mix(s.exp_digits ? 1u : 0u);
    mix(s.sub);
    mix(s.think_pos);
    mix(s.key_extra);
    mix(s.think_done);
    mix(s.lit_pos);
    mix(str_norm);
    mix(s.name_len);
    mix(s.xml_tool);
    mix(s.xml_param);
    mix(s.calls_done);
    mix(s.key_cand);
    mix(s.enum_cand);
    mix(s.tool_cand);
    mix(s.param_cand);
    mix(s.params_emitted);
    mix(static_cast<uint64_t>(s.node + 1));
    mix(static_cast<uint64_t>(s.cur_prop + 1));
    for (int i = 0; i < s.depth; ++i) {
        mix(static_cast<uint64_t>(s.frames[i].node + 1));
        mix(s.frames[i].kind);
        mix(s.frames[i].emitted);
        mix(s.frames[i].count);
    }
    return h;
}

// ---------------------------------------------------------------------------
// Vocabulary index construction
// ---------------------------------------------------------------------------

std::shared_ptr<const GrammarVocabIndex> build_index(
    int vocab_size, int eos_token,
    const std::function<std::string(int64_t)>& decode,
    const std::function<bool(int64_t)>& is_special) {
    auto idx = std::make_shared<GrammarVocabIndex>();
    idx->vocab_size = vocab_size;
    idx->eos_token = eos_token;
    idx->token_bytes.resize(static_cast<size_t>(vocab_size));
    idx->flags.assign(static_cast<size_t>(vocab_size), 0);
    idx->token_lookup.reserve(static_cast<size_t>(vocab_size) * 2);

    for (int i = 0; i < vocab_size; ++i) {
        std::string bytes = decode ? decode(i) : std::string();
        const bool special = is_special && is_special(i);
        uint8_t f = 0;
        if (special) {
            f |= kTokSpecial;
        } else if (!bytes.empty()) {
            bool plain = true;
            bool ws = true;
            bool num = true;
            bool no_nl = true;
            for (char ch : bytes) {
                const uint8_t b = static_cast<uint8_t>(ch);
                if (b == '\n') no_nl = false;
                if (!is_ws_byte(b)) ws = false;
                if (!is_num_byte(b)) num = false;
                if (!is_plain_byte(b)) plain = false;
            }
            size_t chars = 0;
            if (plain) plain = utf8_valid(bytes, chars);
            if (plain) f |= kTokPlain;
            if (ws) f |= kTokWs;
            if (num) f |= kTokNum;
            if (no_nl) f |= kTokNoNl;
        }
        idx->flags[static_cast<size_t>(i)] = f;
        idx->token_bytes[static_cast<size_t>(i)] = bytes;
        if (!special && !bytes.empty()) {
            idx->token_lookup.emplace(std::move(bytes), static_cast<int32_t>(i));
        }
    }

    const int words = idx->mask_words();
    auto alloc = [words]() { return std::vector<uint32_t>(static_cast<size_t>(words), 0u); };
    idx->tmpl_plain = alloc();
    idx->tmpl_ws = alloc();
    idx->tmpl_num_start = alloc();
    idx->tmpl_digits = alloc();
    idx->tmpl_quote_body = alloc();
    idx->tmpl_quote_closed = alloc();
    idx->tmpl_all = alloc();
    idx->tmpl_no_nl = alloc();
    idx->tmpl_plain_len.assign(GrammarVocabIndex::kPlainLenBuckets, alloc());

    for (int i = 0; i < vocab_size; ++i) {
        const uint8_t f = idx->flags[static_cast<size_t>(i)];
        if (f & kTokSpecial) continue;
        const std::string& bytes = idx->token_bytes[static_cast<size_t>(i)];
        if (bytes.empty()) continue;
        idx->tmpl_all[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
        if (f & kTokNoNl) idx->tmpl_no_nl[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
        if (f & kTokWs) {
            idx->ws_tokens.push_back(i);
            idx->tmpl_ws[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
        }
        if (f & kTokNum) idx->num_tokens.push_back(i);
        if (f & kTokPlain) {
            idx->plain_tokens.push_back(i);
            idx->tmpl_plain[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
            const size_t bucket = std::min<size_t>(bytes.size(), GrammarVocabIndex::kPlainLenBuckets - 1);
            idx->tmpl_plain_len[bucket][static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
        }

        // Pure-digit spans are handled by the numeric templates instead of the
        // per-token byte simulation (they dominate large vocabularies).
        bool all_digits = !bytes.empty();
        for (char ch : bytes) {
            if (ch < '0' || ch > '9') { all_digits = false; break; }
        }
        if (all_digits) {
            const size_t w = static_cast<size_t>(i >> 5);
            const uint32_t bit = (1u << (i & 31));
            if (bytes.size() <= 9) idx->tmpl_digits[w] |= bit;
            if (bytes.size() <= 9 && (bytes.size() == 1 || bytes.front() != '0')) {
                idx->tmpl_num_start[w] |= bit;
            }
            continue;  // never simulated: the numeric templates cover every position
        }

        // Tokens that open a string and then stay inside it, and tokens that are a
        // complete JSON string, can be bulk-allowed at a value position.
        if (bytes.size() >= 1 && bytes.front() == '"') {
            const bool closed = bytes.size() >= 2 && bytes.back() == '"';
            const size_t body_begin = 1;
            const size_t body_len = bytes.size() - (closed ? 2 : 1);
            bool body_plain = true;
            for (size_t k = body_begin; k < body_begin + body_len; ++k) {
                if (!is_plain_byte(static_cast<uint8_t>(bytes[k]))) { body_plain = false; break; }
            }
            if (body_plain) {
                size_t chars = 0;
                // Complete UTF-8 inside the body keeps the string on a code point
                // boundary, so the next token also starts on one.
                if (utf8_valid(std::string_view(bytes).substr(body_begin, body_len), chars)) {
                    auto& dst = closed ? idx->tmpl_quote_closed : idx->tmpl_quote_body;
                    dst[static_cast<size_t>(i >> 5)] |= (1u << (i & 31));
                }
            }
        }

        // Tokens that are not pure string content, or that carry JSON/XML
        // structure, numeric spans or literal starts, are checked byte-by-byte
        // when a state needs them.
        const char front = bytes.front();
        bool structural = false;
        for (char ch : bytes) {
            if (is_structural_byte(static_cast<uint8_t>(ch))) { structural = true; break; }
        }
        const bool needs_sim = (f & kTokPlain) == 0 || structural ||
                               front == 't' || front == 'f' || front == 'n';
        if (needs_sim && bytes.size() <= static_cast<size_t>(kSimMaxLen) &&
            static_cast<uint8_t>(front) < 0x80) {
            idx->sim_tokens.push_back(i);
            idx->sim_first_byte[static_cast<uint8_t>(front)].push_back(i);
        }
    }
    return idx;
}

std::mutex g_vocab_mutex;
std::unordered_map<const void*, std::shared_ptr<const GrammarVocabIndex>> g_vocab_cache;

}  // namespace

// ---------------------------------------------------------------------------
// response_format
// ---------------------------------------------------------------------------

ResponseFormatSpec ResponseFormatSpec::parse(const nlohmann::json& body) {
    ResponseFormatSpec spec;
    if (!body.is_object() || !body.contains("response_format") || body["response_format"].is_null()) {
        return spec;
    }
    const auto& rf = body["response_format"];
    if (rf.is_string()) {
        const std::string s = rf.get<std::string>();
        if (s == "json_object") {
            spec.kind = Kind::JsonObject;
        } else if (s != "text") {
            throw std::runtime_error("response_format must be an object or \"json_object\"/\"text\"");
        }
        return spec;
    }
    if (!rf.is_object()) throw std::runtime_error("response_format must be an object");
    const std::string type = rf.value("type", "");
    if (type == "text") return spec;
    if (type == "json_object") {
        spec.kind = Kind::JsonObject;
        return spec;
    }
    if (type != "json_schema") {
        throw std::runtime_error("unsupported response_format.type: " +
                                 (type.empty() ? std::string("<empty>") : type));
    }
    // OpenAI: {"json_schema": {"name": ..., "schema": {...}}}. Some clients send
    // the schema wrapper without `schema`, or `schema` at the top level.
    nlohmann::json schema;
    if (rf.contains("json_schema") && rf["json_schema"].is_object()) {
        const auto& js = rf["json_schema"];
        if (js.contains("schema") && js["schema"].is_object()) {
            schema = js["schema"];
        } else if (js.contains("properties") || js.contains("type")) {
            schema = js;
        }
    } else if (rf.contains("schema") && rf["schema"].is_object()) {
        schema = rf["schema"];
    }
    if (!schema.is_object() || schema.empty()) {
        throw std::runtime_error("response_format json_schema requires a non-empty \"schema\" object");
    }
    spec.kind = Kind::JsonSchema;
    spec.schema = std::move(schema);
    return spec;
}

// ---------------------------------------------------------------------------
// Toggles
// ---------------------------------------------------------------------------

bool constrained_grammar_env_enabled(const char* value) {
    if (!value || !value[0]) return true;
    return std::string_view(value) != "0";
}

bool constrained_grammar_enabled() {
    static const bool enabled = constrained_grammar_env_enabled(std::getenv("NEFON_CONSTRAINED_GRAMMAR"));
    return enabled;
}

bool tool_grammar_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("NEFON_TOOL_GRAMMAR");
        return v && v[0] && std::string_view(v) != "0";
    }();
    return enabled;
}

// ---------------------------------------------------------------------------
// Vocab index factories
// ---------------------------------------------------------------------------

std::shared_ptr<const GrammarVocabIndex> GrammarVocabIndex::from_decoder(
    int vocab_size, int eos_token, const std::function<std::string(int64_t)>& decode,
    const std::function<bool(int64_t)>& is_special) {
    return build_index(vocab_size, eos_token, decode, is_special);
}

std::shared_ptr<const GrammarVocabIndex> GrammarVocabIndex::from_tokenizer(const Qwen4Tokenizer& tok) {
    const void* key = static_cast<const void*>(&tok);
    {
        std::lock_guard<std::mutex> lk(g_vocab_mutex);
        auto it = g_vocab_cache.find(key);
        if (it != g_vocab_cache.end()) return it->second;
    }
    const int vocab = tok.vocab_size();
    auto decoded = std::make_shared<std::vector<std::string>>();
    decoded->resize(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        if (static_cast<size_t>(i) < tok.decoder_.size()) {
            (*decoded)[static_cast<size_t>(i)] = tok.decoder_[static_cast<size_t>(i)];
        }
    }
    const size_t specials = tok.is_special_.size();
    auto idx = build_index(
        vocab, static_cast<int>(tok.eos_token_id()),
        [decoded](int64_t i) {
            if (i < 0 || static_cast<size_t>(i) >= decoded->size()) return std::string();
            return (*decoded)[static_cast<size_t>(i)];
        },
        [&tok, specials](int64_t i) {
            return i >= 0 && static_cast<size_t>(i) < specials && tok.is_special_[static_cast<size_t>(i)];
        });
    {
        std::lock_guard<std::mutex> lk(g_vocab_mutex);
        if (g_vocab_cache.size() > 4) g_vocab_cache.clear();
        g_vocab_cache.emplace(key, idx);
    }
    return idx;
}

// ---------------------------------------------------------------------------
// Host-side masking helpers
// ---------------------------------------------------------------------------

void apply_bitmask_to_logits(float* logits, int vocab_size, const uint32_t* mask) {
    if (!logits || !mask || vocab_size <= 0) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        if (((mask[i >> 5] >> (i & 31)) & 1u) == 0u) logits[i] = neg_inf;
    }
}

namespace {

inline double uniform01(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

}  // namespace

int64_t sample_masked_token(const float* logits, int vocab_size, const uint32_t* mask,
                            float temperature, float top_p, int top_k, uint64_t& rng_state) {
    if (!logits || vocab_size <= 0) return 0;
    auto allowed = [mask](int i) { return !mask || ((mask[i >> 5] >> (i & 31)) & 1u) != 0u; };
    if (temperature <= 1e-5f) {
        int best = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_size; ++i) {
            if (!allowed(i)) continue;
            const float v = logits[i];
            if (best < 0 || v > best_v) { best_v = v; best = i; }
        }
        return best < 0 ? 0 : static_cast<int64_t>(best);
    }
    const int k = (top_k > 0 && top_k < vocab_size) ? top_k : std::min(128, vocab_size);
    std::vector<std::pair<float, int>> cand;
    cand.reserve(static_cast<size_t>(k) + 1);
    float min_in_heap = -1e30f;
    for (int i = 0; i < vocab_size; ++i) {
        if (!allowed(i)) continue;
        const float v = logits[i];
        if (static_cast<int>(cand.size()) < k) {
            cand.emplace_back(v, i);
            if (static_cast<int>(cand.size()) == k) {
                std::make_heap(cand.begin(), cand.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
                min_in_heap = cand.front().first;
            }
        } else if (v > min_in_heap) {
            std::pop_heap(cand.begin(), cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.back() = {v, i};
            std::push_heap(cand.begin(), cand.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });
            min_in_heap = cand.front().first;
        }
    }
    if (cand.empty()) return 0;
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const float inv_t = 1.0f / temperature;
    const float max_v = cand[0].first;
    std::vector<double> probs(cand.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>((cand[i].first - max_v) * inv_t));
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;
    size_t keep = cand.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) { keep = i + 1; break; }
        }
    }
    double renorm = 0.0;
    for (size_t i = 0; i < keep; ++i) renorm += probs[i];
    const double r = uniform01(rng_state) * renorm;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return static_cast<int64_t>(cand[i].second);
    }
    return static_cast<int64_t>(cand[keep - 1].second);
}

}  // namespace hf
namespace hf {

// ---------------------------------------------------------------------------
// ConstrainedGrammar
// ---------------------------------------------------------------------------

struct ConstrainedGrammar::Impl {
    struct CacheEntry {
        bool valid = false;
        uint64_t sig = 0;
        uint64_t age = 0;
        std::vector<uint32_t> words;
    };

    std::shared_ptr<const GrammarVocabIndex> vocab;
    Spec spec;
    State state;
    bool finished = false;
    bool failed = false;
    Stats stats;
    uint64_t tick = 0;
    std::array<CacheEntry, kCacheEntries> cache;
    std::vector<uint32_t> scratch;

    int words = 0;

    void init(const State& s) {
        state = s;
        words = vocab->mask_words();
        scratch.assign(static_cast<size_t>(words), 0u);
        cache[0].words.assign(static_cast<size_t>(words), 0u);
    }

    bool can_finish() const { return state_can_finish(spec, state); }

    void compute_mask(uint32_t* out) {
        std::fill(out, out + words, 0u);

        auto set_bit = [out](int i) { out[i >> 5] |= (1u << (i & 31)); };
        auto is_set = [out](int i) { return ((out[i >> 5] >> (i & 31)) & 1u) != 0u; };
        auto or_bits = [&](const std::vector<uint32_t>& t) {
            for (int i = 0; i < words; ++i) out[i] |= t[static_cast<size_t>(i)];
        };

        // 1. Bulk buckets that are valid by construction.
        if (state_is_free_text(spec, state)) {
            if (state.phase == Phase::ThinkBody) {
                or_bits(vocab->tmpl_all);
            } else if (spec.nodes[state.node].max_len < 0) {
                or_bits(vocab->tmpl_no_nl);  // raw <parameter> text, single line
            }
        } else if (state_allows_string_content(spec, state)) {
            const Node& node = spec.nodes[state.node];
            if (node.max_len >= 0) {
                const int remaining = node.max_len - static_cast<int>(state.str_chars);
                const int bucket_cap = std::min(remaining, GrammarVocabIndex::kPlainLenBuckets - 1);
                for (int bk = 0; bk <= bucket_cap; ++bk) {
                    or_bits(vocab->tmpl_plain_len[static_cast<size_t>(bk)]);
                }
            } else {
                or_bits(vocab->tmpl_plain);
            }
        }
        if (state_allows_ws_bulk(spec, state)) or_bits(vocab->tmpl_ws);
        // XML parameter value start: a string parameter is raw text, so the whole
        // single-line bucket applies before the first byte is inspected.
        if (state.phase == Phase::ValueStart && state.xml_tool < spec.tools.size() &&
            state.xml_param < spec.tools[state.xml_tool].params.size()) {
            const int32_t pnode = spec.tools[state.xml_tool].params[state.xml_param].node;
            if (pnode >= 0 && spec.nodes[pnode].type == NType::String &&
                spec.nodes[pnode].enum_values.empty() && spec.nodes[pnode].max_len < 0) {
                or_bits(vocab->tmpl_no_nl);
            }
        }
        // Free-form object keys (additionalProperties) accept any plain byte.
        if (state.phase == Phase::ObjKey && state.key_extra) or_bits(vocab->tmpl_plain);
        // Numeric positions: whole pure-digit tokens instead of per-token checks.
        int32_t number_node = -1;
        if (state.phase == Phase::Value) {
            number_node = state.node < 0 ? spec.root : state.node;
        } else if (state.phase == Phase::ArrayStart) {
            const int32_t items = spec.nodes[state.frames[state.depth - 1].node].items;
            number_node = items < 0 ? spec.any_node : items;
        } else if (state.phase == Phase::ValueStart && state.xml_tool < spec.tools.size() &&
                   state.xml_param < spec.tools[state.xml_tool].params.size()) {
            const int32_t pnode = spec.tools[state.xml_tool].params[state.xml_param].node;
            number_node = pnode < 0 ? spec.any_node : pnode;
        }
        if (number_node >= 0 && node_allows_number(spec, number_node)) or_bits(vocab->tmpl_num_start);
        // String values: `"` + plain content tokens open a string and stay inside it.
        if (state.phase == Phase::Value && node_allows_free_string(spec, state.node < 0 ? spec.root : state.node)) {
            or_bits(vocab->tmpl_quote_body);
            const int32_t nd = state.node < 0 ? spec.root : state.node;
            const bool short_ok = nd < 0 || nd >= static_cast<int32_t>(spec.nodes.size()) ||
                                  spec.nodes[nd].type != NType::String || spec.nodes[nd].min_len <= 0;
            if (short_ok) or_bits(vocab->tmpl_quote_closed);
        }
        if (state.phase == Phase::Number) {
            if (state.num_state == 0) {
                if ((state.num_flags & 1u) == 0u) or_bits(vocab->tmpl_num_start);
            } else {
                or_bits(vocab->tmpl_digits);
            }
        }

        // 2. Byte-level verification of the remaining candidates, grouped by first byte.
        const Ctx cx{spec};
        // A token that stays inside a length-bounded string cannot be longer than
        // the room that is left. Tokens that may close the string are exempt.
        bool str_bound = false;
        size_t str_remaining = 0;
        if (state.node >= 0 && state.node < static_cast<int32_t>(spec.nodes.size()) &&
            (state.phase == Phase::StrBody || state.phase == Phase::XmlStrValue) &&
            spec.nodes[state.node].max_len >= 0) {
            str_bound = true;
            const int remaining = spec.nodes[state.node].max_len - static_cast<int>(state.str_chars);
            str_remaining = static_cast<size_t>(std::max(0, remaining));
        }
        bool first_ok[256];
        for (int b = 0; b < 256; ++b) {
            State t = state;
            first_ok[b] = step(cx, t, static_cast<uint8_t>(b));
        }
        for (int b = 0; b < 256; ++b) {
            if (!first_ok[b]) continue;
            for (int32_t tok : vocab->sim_first_byte[static_cast<size_t>(b)]) {
                if (is_set(tok)) continue;
                const std::string& bytes = vocab->token_bytes[static_cast<size_t>(tok)];
                // Plain tokens carry no quote/escape, so all their bytes are string
                // content: they cannot be longer than the remaining room.
                if (str_bound && (vocab->flags[static_cast<size_t>(tok)] & kTokPlain) &&
                    bytes.size() > str_remaining) {
                    continue;
                }
                State t = state;
                bool ok = true;
                for (char ch : bytes) {
                    if (!step(cx, t, static_cast<uint8_t>(ch))) { ok = false; break; }
                }
                if (ok) set_bit(tok);
            }
        }

        // 3. Name/enum continuation tokens come from the token dictionary instead
        //    of a 248K scan: every prefix of the remaining literal text.
        auto add_literal_tokens = [&](std::string_view text, bool allow_close) {
            for (size_t k = 1; k <= text.size(); ++k) {
                auto it = vocab->token_lookup.find(std::string(text.substr(0, k)));
                if (it != vocab->token_lookup.end()) set_bit(it->second);
            }
            if (allow_close) {
                std::string closed(text);
                closed.push_back('"');
                auto it = vocab->token_lookup.find(closed);
                if (it != vocab->token_lookup.end()) set_bit(it->second);
            }
        };

        if (state.phase == Phase::ObjKeyOrEnd) {
            // Only the key quote can start a key; property names are matched later.
            auto q = vocab->token_lookup.find("\"");
            if (q != vocab->token_lookup.end()) set_bit(q->second);
        } else if (state.phase == Phase::ObjKey && !state.key_extra) {
            const Node& node = spec.nodes[state.frames[state.depth - 1].node];
            for (size_t i = 0; i < node.props.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                if (!bit_has(state.key_cand, static_cast<int>(i))) continue;
                const std::string& name = node.props[i].name;
                if (name.size() < state.str_chars) continue;
                add_literal_tokens(std::string_view(name).substr(state.str_chars), /*allow_close=*/true);
            }
        } else if (state.phase == Phase::StrBody && state.node >= 0 &&
                   !spec.nodes[state.node].enum_values.empty()) {
            const Node& node = spec.nodes[state.node];
            for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                if (!bit_has(state.enum_cand, static_cast<int>(i))) continue;
                const std::string& value = node.enum_values[i];
                if (value.size() < state.str_chars) continue;
                add_literal_tokens(std::string_view(value).substr(state.str_chars), /*allow_close=*/true);
            }
        } else if (state.phase == Phase::FuncName) {
            for (size_t i = 0; i < spec.tools.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                if (!bit_has(state.tool_cand, static_cast<int>(i))) continue;
                const std::string& name = spec.tools[i].name;
                if (name.size() < state.name_len) continue;
                add_literal_tokens(std::string_view(name).substr(state.name_len), /*allow_close=*/false);
            }
        } else if (state.phase == Phase::ParamName) {
            const auto& tool = spec.tools[state.xml_tool];
            for (size_t i = 0; i < tool.params.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                if (!bit_has(state.param_cand, static_cast<int>(i))) continue;
                const std::string& name = tool.params[i].name;
                if (name.size() < state.name_len) continue;
                add_literal_tokens(std::string_view(name).substr(state.name_len), /*allow_close=*/false);
            }
        } else if (state.phase == Phase::XmlStrValue && state.node >= 0 &&
                   !spec.nodes[state.node].enum_values.empty()) {
            const Node& node = spec.nodes[state.node];
            for (size_t i = 0; i < node.enum_values.size() && i < static_cast<size_t>(kMaxProps); ++i) {
                if (!bit_has(state.enum_cand, static_cast<int>(i))) continue;
                const std::string& value = node.enum_values[i];
                if (value.size() < state.str_chars) continue;
                add_literal_tokens(std::string_view(value).substr(state.str_chars), /*allow_close=*/false);
            }
        } else if (state.phase == Phase::Literal) {
            const std::string_view lit = (state.sub == 0) ? std::string_view("true")
                                        : (state.sub == 1) ? std::string_view("false")
                                                           : std::string_view("null");
            if (state.lit_pos < lit.size()) add_literal_tokens(lit.substr(state.lit_pos), /*allow_close=*/false);
        } else if (state.phase == Phase::Escape) {
            for (const char* e : {"\"", "\\", "/", "b", "f", "n", "r", "t", "u"}) {
                auto it = vocab->token_lookup.find(e);
                if (it != vocab->token_lookup.end()) set_bit(it->second);
            }
        } else if (state.phase == Phase::Unicode) {
            // Remaining hex digits of a \uXXXX escape.
            for (const char* h : {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                                  "a", "b", "c", "d", "e", "f", "A", "B", "C", "D", "E", "F"}) {
                auto it = vocab->token_lookup.find(h);
                if (it != vocab->token_lookup.end()) set_bit(it->second);
            }
        }

        // 3b. Fixed-tag continuations (Qwen XML delimiters). Tokens made of ordinary
        //     letters are not byte-simulated, so resolve them from the dictionary.
        if (state.phase == Phase::LitRoot && state.sub == 2) {
            for (std::string_view candidate : {kToolCallOpen, kThinkOpen}) {
                if (state.lit_pos < candidate.size()) {
                    add_literal_tokens(candidate.substr(state.lit_pos), /*allow_close=*/false);
                }
            }
        } else {
            const std::string_view lit = literal_suffix(state);
            if (!lit.empty()) add_literal_tokens(lit, /*allow_close=*/false);
        }

        // 4. End of generation.
        if (can_finish() && vocab->eos_token >= 0 && vocab->eos_token < vocab->vocab_size) {
            set_bit(vocab->eos_token);
        }
    }
};

ConstrainedGrammar::ConstrainedGrammar(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ConstrainedGrammar::~ConstrainedGrammar() = default;

const GrammarVocabIndex& ConstrainedGrammar::vocab() const { return *impl_->vocab; }
int ConstrainedGrammar::mask_words() const { return impl_->words; }
bool ConstrainedGrammar::finished() const { return impl_->finished; }
bool ConstrainedGrammar::failed() const { return impl_->failed; }
bool ConstrainedGrammar::can_finish() const { return impl_->can_finish(); }
ConstrainedGrammar::Stats ConstrainedGrammar::stats() const { return impl_->stats; }

ConstrainedGrammar::Ptr ConstrainedGrammar::json_object(std::shared_ptr<const GrammarVocabIndex> vocab) {
    auto impl = std::make_unique<Impl>();
    impl->vocab = std::move(vocab);
    impl->spec.kind = GrammarKind::JsonObject;
    Node any;
    any.type = NType::Any;
    impl->spec.any_node = add_node(impl->spec, std::move(any));
    Node root;
    root.type = NType::Object;
    root.additional = true;
    root.additional_node = impl->spec.any_node;
    impl->spec.root = add_node(impl->spec, std::move(root));
    State s;
    s.phase = Phase::Value;
    s.node = impl->spec.root;
    impl->init(s);
    return Ptr(new ConstrainedGrammar(std::move(impl)));
}

ConstrainedGrammar::Ptr ConstrainedGrammar::json_schema(std::shared_ptr<const GrammarVocabIndex> vocab,
                                                        const nlohmann::json& schema) {
    auto impl = std::make_unique<Impl>();
    impl->vocab = std::move(vocab);
    impl->spec.kind = GrammarKind::JsonSchema;
    Node any;
    any.type = NType::Any;
    impl->spec.any_node = add_node(impl->spec, std::move(any));
    impl->spec.root = compile_schema(schema, impl->spec, 0);
    if (impl->spec.root < 0) impl->spec.root = impl->spec.any_node;
    State s;
    s.phase = Phase::Value;
    s.node = impl->spec.root;
    impl->init(s);
    return Ptr(new ConstrainedGrammar(std::move(impl)));
}

namespace {

// Ordered parameter list for a tool: `required` declaration order first, then the
// remaining properties (same order as GaaDLiteDrafter::extract_tools).
void collect_params(const nlohmann::json& schema, XmlTool& tool, Spec& spec, int depth) {
    if (!schema.is_object()) return;
    std::vector<std::string> order;
    if (schema.contains("required") && schema["required"].is_array()) {
        for (const auto& r : schema["required"]) {
            if (r.is_string()) order.push_back(r.get<std::string>());
        }
    }
    std::vector<std::string> props;
    if (schema.contains("properties") && schema["properties"].is_object()) {
        for (auto it = schema["properties"].begin(); it != schema["properties"].end(); ++it) {
            props.push_back(it.key());
        }
    }
    auto push = [&](const std::string& name, bool required, const nlohmann::json& node_schema) {
        XmlParam p;
        p.name = name;
        p.required = required;
        p.node = compile_schema(node_schema, spec, depth + 1);
        tool.params.push_back(std::move(p));
    };
    for (const auto& name : order) {
        if (schema.contains("properties") && schema["properties"].contains(name)) {
            push(name, true, schema["properties"][name]);
        } else {
            push(name, true, schema);
        }
    }
    for (const auto& name : props) {
        if (std::find(order.begin(), order.end(), name) != order.end()) continue;
        push(name, false, schema["properties"][name]);
    }
}

// True when the mask allows exactly one deterministic continuation. Scans whole
// words (`popcount`) instead of all 248K token ids, so it costs a few microseconds.
int32_t forced_token_from_mask(const GrammarVocabIndex& idx, const uint32_t* words, int64_t& out) {
    const int nwords = idx.mask_words();
    int found = -1;
    for (int w = 0; w < nwords; ++w) {
        uint32_t bits = words[w];
        if (idx.eos_token >= 0 && (idx.eos_token >> 5) == w) {
            bits &= ~(1u << (idx.eos_token & 31));
        }
        if (bits == 0u) continue;
        if (std::popcount(bits) > 1) return 0;
        if (found >= 0) return 0;
        found = (w << 5) + std::countr_zero(bits);
    }
    if (found < 0) return -1;
    out = found;
    return 1;
}

}  // namespace

ConstrainedGrammar::Ptr ConstrainedGrammar::xml_tool_calls(std::shared_ptr<const GrammarVocabIndex> vocab,
                                                           const nlohmann::json& tools, Options opt) {
    auto impl = std::make_unique<Impl>();
    impl->vocab = std::move(vocab);
    impl->spec.kind = GrammarKind::XmlTools;
    impl->spec.allow_think = opt.allow_think;
    impl->spec.require_tool_call = opt.require_tool_call;
    Node any;
    any.type = NType::Any;
    impl->spec.any_node = add_node(impl->spec, std::move(any));

    if (tools.is_array()) {
        for (const auto& tool : tools) {
            if (!tool.is_object()) continue;
            const nlohmann::json* fn = &tool;
            if (tool.contains("function") && tool["function"].is_object()) fn = &tool["function"];
            XmlTool t;
            if (fn->contains("name") && (*fn)["name"].is_string()) {
                t.name = (*fn)["name"].get<std::string>();
            }
            if (t.name.empty()) continue;
            const nlohmann::json* schema = nullptr;
            if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
                schema = &(*fn)["parameters"];
            } else if (fn->contains("input_schema") && (*fn)["input_schema"].is_object()) {
                schema = &(*fn)["input_schema"];
            }
            if (schema) collect_params(*schema, t, impl->spec, 0);
            impl->spec.tools.push_back(std::move(t));
        }
    }
    if (!opt.forced_tool.empty()) {
        for (size_t i = 0; i < impl->spec.tools.size(); ++i) {
            if (impl->spec.tools[i].name == opt.forced_tool) {
                impl->spec.forced_tool = static_cast<int>(i);
                break;
            }
        }
    }
    State s;
    s.phase = Phase::XmlStart;
    if (impl->spec.forced_tool >= 0) {
        s.tool_cand = 1ull << impl->spec.forced_tool;
    } else {
        for (size_t i = 0; i < impl->spec.tools.size() && i < static_cast<size_t>(kMaxProps); ++i) {
            s.tool_cand |= (1ull << i);
        }
    }
    impl->init(s);
    return Ptr(new ConstrainedGrammar(std::move(impl)));
}

const uint32_t* ConstrainedGrammar::mask() {
    fill_mask(impl_->scratch.data());
    return impl_->scratch.data();
}

void ConstrainedGrammar::fill_mask(uint32_t* words_out) {
    if (!words_out) return;
    if (impl_->failed) {
        std::fill(words_out, words_out + impl_->words, 0u);
        const int eos = impl_->vocab->eos_token;
        if (eos >= 0 && eos < impl_->vocab->vocab_size) words_out[eos >> 5] |= (1u << (eos & 31));
        return;
    }
    const uint64_t sig = state_signature(impl_->spec, impl_->state);
    for (auto& e : impl_->cache) {
        if (e.valid && e.sig == sig) {
            const auto t0 = SteadyClock::now();
            std::memcpy(words_out, e.words.data(), impl_->vocab->mask_bytes());
            impl_->stats.hit_us += us_since(t0);
            ++impl_->stats.mask_hits;
            e.age = ++impl_->tick;
            return;
        }
    }
    const auto t0 = SteadyClock::now();
    impl_->compute_mask(words_out);
    impl_->stats.miss_us += us_since(t0);
    ++impl_->stats.mask_misses;

    Impl::CacheEntry* slot = &impl_->cache[0];
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (auto& e : impl_->cache) {
        if (!e.valid) { slot = &e; break; }
        if (e.age < oldest) { oldest = e.age; slot = &e; }
    }
    slot->valid = true;
    slot->sig = sig;
    slot->age = ++impl_->tick;
    if (slot->words.size() != static_cast<size_t>(impl_->words)) {
        slot->words.assign(static_cast<size_t>(impl_->words), 0u);
    }
    std::memcpy(slot->words.data(), words_out, impl_->vocab->mask_bytes());
}

bool ConstrainedGrammar::accept_text(std::string_view bytes) {
    const Ctx cx{impl_->spec};
    for (char ch : bytes) {
        if (!step(cx, impl_->state, static_cast<uint8_t>(ch))) {
            impl_->failed = true;
            return false;
        }
    }
    return true;
}

bool ConstrainedGrammar::accept_token(int64_t id) {
    if (impl_->finished) return true;
    const auto& idx = *impl_->vocab;
    if (id < 0 || id >= idx.vocab_size) {
        impl_->failed = true;
        return false;
    }
    if (id == idx.eos_token || (idx.flags[static_cast<size_t>(id)] & kTokSpecial) != 0) {
        const bool ok = impl_->can_finish();
        if (!ok) impl_->failed = true;
        impl_->finished = true;
        return ok;
    }
    const std::string& bytes = idx.token_bytes[static_cast<size_t>(id)];
    if (bytes.empty()) {
        impl_->failed = true;
        return false;
    }
    return accept_text(bytes);
}

int ConstrainedGrammar::preview_draft_prefix(
    const int32_t* drafts, int K, uint32_t* out_masks_flat, int max_valid_k
) {
    if (!out_masks_flat || impl_->words <= 0) return 0;
    const State saved_state = impl_->state;
    const bool saved_fin = impl_->finished;
    const bool saved_fail = impl_->failed;

    const int mw = impl_->words;
    const int vocab_sz = impl_->vocab->vocab_size;
    const int lim = std::max(0, std::min(K, max_valid_k));
    int valid_k = 0;

    for (int i = 0; i <= lim; ++i) {
        uint32_t* cur_mask = out_masks_flat + static_cast<size_t>(i) * mw;
        fill_mask(cur_mask);
        if (i == lim || !drafts || impl_->finished || impl_->failed) break;
        const int32_t tk = drafts[i];
        if (tk < 0 || tk >= vocab_sz) break;
        if (tk == impl_->vocab->eos_token || (impl_->vocab->flags[static_cast<size_t>(tk)] & kTokSpecial) != 0) break;
        if (((cur_mask[tk >> 5] >> (tk & 31)) & 1u) == 0u) break;
        if (!accept_token(tk)) break;
        if (impl_->failed || impl_->finished) break;
        valid_k = i + 1;
    }

    impl_->state = saved_state;
    impl_->finished = saved_fin;
    impl_->failed = saved_fail;
    return valid_k;
}

int32_t ConstrainedGrammar::try_get_forced_token(int64_t& out_token) {
    const uint32_t* words = mask();
    return forced_token_from_mask(*impl_->vocab, words, out_token);
}

int32_t ConstrainedGrammar::forced_token_of(const uint32_t* mask_words, int64_t& out_token) const {
    if (!mask_words) return -1;
    return forced_token_from_mask(*impl_->vocab, mask_words, out_token);
}

std::string_view ConstrainedGrammar::forced_literal() const { return literal_suffix(impl_->state); }

}  // namespace hf
