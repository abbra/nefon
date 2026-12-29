#pragma once

// Server-side glue for native constrained decoding.
//
// Builds a per-request `ConstrainedGrammar` from `response_format`
// (`json_object` / `json_schema`) or - opt-in through `NEFON_TOOL_GRAMMAR=1` -
// from the request `tools` as the Qwen4 XML tool-call grammar, then samples each
// step from grammar-masked logits.
//
// Sampling is done on the host (`copy_last_logits_to_host` + `apply_bitmask`),
// which keeps the GPU sampler and the speculative decoders untouched: while a
// grammar is active the request runs the deterministic single-token path and the
// server disables speculation/batching for it. `launch_apply_token_bitmask()` in
// `sampler_248k.cuh` is the ready-made GPU fast path for the same bitmask
// (31 KiB, one coalesced pass) once the engine-side hook lands.
//
// Toggles: `NEFON_CONSTRAINED_GRAMMAR=0` disables all masking (exact baseline),
// `NEFON_TOOL_GRAMMAR=1` enables the automatic XML tool grammar.

#include <cstdint>
#include <string>
#include <vector>

#include "constrained_grammar.hpp"
#include "json.hpp"
#include "server_helpers.hpp"
#include "tokenizer.hpp"

namespace hf {

class ConstrainedDecoding {
public:
    // Parse `response_format` / `tool_choice` and build the grammar. Throws
    // std::runtime_error (client-safe message) for a malformed response_format.
    void configure(const Qwen4Tokenizer& tok, const nlohmann::json& body,
                   const nlohmann::json& tools, const ToolChoiceSpec& tool_choice,
                   bool thinking) {
        grammar_.reset();
        steered_ = false;
        if (!constrained_grammar_enabled()) return;

        const ResponseFormatSpec rf = ResponseFormatSpec::parse(body);
        const bool tool_mode = tool_grammar_enabled() && !rf.active() && tool_choice.forces_tool() &&
                               tools.is_array() && !tools.empty();
        if (!rf.active() && !tool_mode) return;

        auto index = GrammarVocabIndex::from_tokenizer(tok);
        if (rf.kind == ResponseFormatSpec::Kind::JsonObject) {
            grammar_ = ConstrainedGrammar::json_object(index);
        } else if (rf.kind == ResponseFormatSpec::Kind::JsonSchema) {
            grammar_ = ConstrainedGrammar::json_schema(index, rf.schema);
        } else {
            ConstrainedGrammar::Options opt;
            opt.allow_think = thinking;
            opt.require_tool_call = true;
            if (tool_choice.mode == ToolChoiceMode::Named) opt.forced_tool = tool_choice.function_name;
            grammar_ = ConstrainedGrammar::xml_tool_calls(index, tools, opt);
        }
        if (!grammar_) return;
        mask_.assign(static_cast<size_t>(grammar_->mask_words()), 0u);
        logits_.resize(static_cast<size_t>(grammar_->vocab().vocab_size));
    }

    // True while this request must be sampled with the grammar mask.
    bool active() const { return grammar_ && !steered_ && !grammar_->finished(); }

    // Feed every emitted token (sampled or injected) back into the automaton.
    // A rejected token fails open: masking stops and the request continues
    // unconstrained instead of corrupting the sequence.
    void observe(int64_t token_id) {
        if (!active()) return;
        if (!grammar_->accept_token(token_id)) steered_ = true;
    }

    // Grammar-masked replacement for `engine.sample_token_gpu(sp, step)`.
    template <class Engine, class Params>
    int64_t sample_next(Engine& engine, const Params& sp, uint64_t step) {
        if (!active()) return engine.sample_token_gpu(sp, step);
        engine.copy_last_logits_to_host(logits_);
        grammar_->fill_mask(mask_.data());
        int64_t forced = -1;
        if (grammar_->forced_token_of(mask_.data(), forced) == 1) return forced;  // GaaD-lite fast path
        uint64_t rng = sp.seed ^ (step * 0x9E3779B97F4A7C15ull);
        return sample_masked_token(logits_.data(), static_cast<int>(logits_.size()), mask_.data(),
                                   sp.temperature, sp.top_p, sp.top_k, rng);
    }

    const ConstrainedGrammar* grammar() const { return grammar_.get(); }
    ConstrainedGrammar* grammar() { return grammar_.get(); }

private:
    ConstrainedGrammar::Ptr grammar_;
    std::vector<uint32_t> mask_;
    std::vector<float> logits_;
    bool steered_ = false;
};

}  // namespace hf
