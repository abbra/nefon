#pragma once

// Constrained decoding engine (100% self-contained C++20, zero downloads, zero Python).
//
// Compiles an OpenAI `response_format` (`json_object` / `json_schema`) or the
// Qwen4 XML tool-call grammar derived from `tools` into a byte-level pushdown
// automaton and turns it into a per-step `uint32_t` token bitmask
// (`ceil(vocab_size / 32)` words = 31 KiB for the 248,320-token vocabulary).
//
// Performance model (see `GrammarVocabIndex`):
//   * the vocabulary is classified ONCE at model load (ASCII / UTF-8 / plain
//     string-interior / whitespace / numeric / structural / special tokens) and
//     cached process-wide, so a per-step mask never re-scans 248K strings;
//   * the current automaton state is hashed into a canonical signature and its
//     mask is memoized in a small LRU (`< 10 us/token` steady state);
//   * `try_get_forced_token()` / `forced_literal()` expose the deterministic
//     single-token / single-literal continuations so the `GaaD-lite` jump
//     forward path can skip sampling entirely.
//
// Runtime toggles (read once, `CONTRIBUTING.md` opt-out convention):
//   NEFON_CONSTRAINED_GRAMMAR=0  disables all grammar masking (exact baseline).
//   NEFON_TOOL_GRAMMAR=1         opts into the automatic Qwen4 XML tool grammar
//                                for `tool_choice: required` / named function.
//
// Unsupported JSON Schema keywords are ignored (never rejected) so a request can
// never fail because of a schema the engine does not model: numeric bounds
// (`minimum`/`maximum`), `pattern`, `format`, `minItems`/`maxItems`,
// `allOf` merging beyond object-property union, and numeric `enum` values.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "json.hpp"

namespace hf {

class Qwen4Tokenizer;

// ---------------------------------------------------------------------------
// Runtime toggles
// ---------------------------------------------------------------------------

// Parsed NEFON_CONSTRAINED_GRAMMAR: unset / empty / anything but "0" -> enabled.
bool constrained_grammar_env_enabled(const char* value);
bool constrained_grammar_enabled();  // NEFON_CONSTRAINED_GRAMMAR, default on
bool tool_grammar_enabled();         // NEFON_TOOL_GRAMMAR, default off

// ---------------------------------------------------------------------------
// response_format
// ---------------------------------------------------------------------------

struct ResponseFormatSpec {
    enum class Kind { None, JsonObject, JsonSchema };
    Kind kind = Kind::None;
    nlohmann::json schema;  // populated for JsonSchema

    bool active() const { return kind != Kind::None; }

    // Parse `response_format` out of a chat-completions request body.
    // Accepts `{"type":"json_object"}`, `{"type":"json_schema", ...}` and
    // `{"type":"text"}`. Throws std::runtime_error with a client-safe message
    // for malformed/unknown values.
    static ResponseFormatSpec parse(const nlohmann::json& body);
};

// ---------------------------------------------------------------------------
// Vocabulary index (built once per tokenizer, shared across requests)
// ---------------------------------------------------------------------------

enum : uint8_t {
    kTokPlain = 1u << 0,   // valid complete UTF-8, no '"', no '\\', no C0 control
    kTokWs    = 1u << 1,   // only ' ', '\n', '\r', '\t'
    kTokNum   = 1u << 2,   // only '-', '+', '0'-'9', '.', 'e', 'E'
    kTokNoNl  = 1u << 3,   // contains no '\n' (raw <parameter> text)
    kTokSpecial = 1u << 4, // tokenizer special token -> never sampled
};

struct GrammarVocabIndex {
    int vocab_size = 0;
    int eos_token = -1;

    std::vector<std::string> token_bytes;  // decoded bytes per token id
    std::vector<uint8_t> flags;

    std::vector<int32_t> plain_tokens;     // bulk-allowable inside JSON strings
    std::vector<int32_t> ws_tokens;        // whitespace-only
    std::vector<int32_t> num_tokens;       // number-alphabet only
    std::vector<int32_t> sim_tokens;       // need byte-level simulation
    std::array<std::vector<int32_t>, 256> sim_first_byte;
    // Literal lookup (token bytes -> id) for name/enum continuation prefixes.
    std::unordered_map<std::string, int32_t> token_lookup;

    // Precomputed bitmask templates (mask_words() words each).
    std::vector<uint32_t> tmpl_plain;
    std::vector<uint32_t> tmpl_ws;
    std::vector<uint32_t> tmpl_num_start;  // pure-digit tokens valid at a number start
    std::vector<uint32_t> tmpl_digits;     // pure-digit tokens valid inside a number
    std::vector<uint32_t> tmpl_quote_body; // `"` + plain content: opens a string and stays inside
    std::vector<uint32_t> tmpl_quote_closed;  // `"` + plain content + `"`: a complete JSON string
    std::vector<uint32_t> tmpl_all;      // every non-special token
    std::vector<uint32_t> tmpl_no_nl;    // every non-special token without '\n'
    std::vector<std::vector<uint32_t>> tmpl_plain_len;  // [len 0..31] + [32 = ">= 32"]

    int mask_words() const { return (vocab_size + 31) / 32; }
    size_t mask_bytes() const { return static_cast<size_t>(mask_words()) * sizeof(uint32_t); }

    static constexpr int kPlainLenBuckets = 33;  // exact 0..31, then ">= 32"

    // Build from an arbitrary decoder (unit tests use a synthetic 248K vocab).
    // `is_special` marks tokenizer special tokens, which are never sampled.
    static std::shared_ptr<const GrammarVocabIndex> from_decoder(
        int vocab_size, int eos_token,
        const std::function<std::string(int64_t)>& decode,
        const std::function<bool(int64_t)>& is_special = {});

    // Build from (and process-cache for) a loaded tokenizer.
    static std::shared_ptr<const GrammarVocabIndex> from_tokenizer(const Qwen4Tokenizer& tok);
};

// ---------------------------------------------------------------------------
// Host-side masking helpers (CUDA/HIP mirror: launch_apply_token_bitmask)
// ---------------------------------------------------------------------------

// Set every logit whose mask bit is clear to -INFINITY. `mask == nullptr` is a
// no-op (zero overhead when no grammar constraint is active).
void apply_bitmask_to_logits(float* logits, int vocab_size, const uint32_t* mask);

// Masked equivalent of the server's sampler: greedy when `temperature <= 1e-5f`,
// otherwise top-k / top-p nucleus sampling restricted to the mask.
int64_t sample_masked_token(const float* logits, int vocab_size, const uint32_t* mask,
                            float temperature, float top_p, int top_k,
                            uint64_t& rng_state);

// ---------------------------------------------------------------------------
// Constrained grammar (one instance per request)
// ---------------------------------------------------------------------------

class ConstrainedGrammar {
public:
    struct Options {
        bool allow_think = false;      // permit ` thinking ... </think>` before the constrained body
        std::string forced_tool;       // tool_choice: {"type":"function","function":{"name":...}}
        bool require_tool_call = false; // EOS only after at least one <tool_call>
    };

    struct Stats {
        uint64_t mask_misses = 0;   // full mask computations
        uint64_t mask_hits = 0;     // memoized mask lookups
        double miss_us = 0.0;       // total time spent in full computations
        double hit_us = 0.0;        // total time spent in memoized copies
    };

    using Ptr = std::unique_ptr<ConstrainedGrammar>;

    ~ConstrainedGrammar();
    ConstrainedGrammar(const ConstrainedGrammar&) = delete;
    ConstrainedGrammar& operator=(const ConstrainedGrammar&) = delete;

    // `{"type":"json_object"}`: any JSON object (additionalProperties allowed).
    static Ptr json_object(std::shared_ptr<const GrammarVocabIndex> vocab);
    // `{"type":"json_schema", ...}`: the compiled schema subset.
    static Ptr json_schema(std::shared_ptr<const GrammarVocabIndex> vocab,
                           const nlohmann::json& schema);
    // Qwen4 XML tool-call grammar generated from OpenAI / Anthropic `tools`.
    static Ptr xml_tool_calls(std::shared_ptr<const GrammarVocabIndex> vocab,
                              const nlohmann::json& tools, Options opt);

    const GrammarVocabIndex& vocab() const;
    int mask_words() const;

    // Current allowed-token set into `words[mask_words()]` (memoized).
    void fill_mask(uint32_t* words);
    // Convenience overload returning a reference to an internal scratch buffer.
    const uint32_t* mask();

    // Advance the automaton by one sampled token. Returns false on a grammar
    // violation (the token must not be committed). Stop tokens end generation.
    bool accept_token(int64_t id);
    // Advance by raw UTF-8 bytes (tests / prefill of a forced prefix).
    bool accept_text(std::string_view bytes);

    // Non-mutating speculative draft preview: validates the longest grammar-legal
    // prefix of `drafts[0..K-1]` (capped by `max_valid_k`), fills `(valid_k + 1)`
    // consecutive allowed-token masks into `out_masks_flat` (stride = `mask_words()`),
    // and restores the exact pre-preview automaton state before returning `valid_k`.
    int preview_draft_prefix(const int32_t* drafts, int K, uint32_t* out_masks_flat, int max_valid_k);

    bool finished() const;     // a stop token was accepted
    bool failed() const;       // a violation was observed
    bool can_finish() const;   // EOS is allowed in the current state

    // Forced-token fast path (`GaaD-lite` synergy): 1 = `out_token` is the only
    // allowed token besides EOS, 0 = ambiguous, -1 = dead end.
    int32_t try_get_forced_token(int64_t& out_token);
    // Same query for an already computed mask (avoids the memo refill).
    int32_t forced_token_of(const uint32_t* mask_words, int64_t& out_token) const;

    // Deterministic literal continuation currently being matched (e.g.
    // `"</parameter>\n</function>\n</tool_call>"`); empty when ambiguous.
    std::string_view forced_literal() const;

    Stats stats() const;

private:
    struct Impl;
    explicit ConstrainedGrammar(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace hf
