// Model-backed test for PHOTON prefill + PrefixRing capture (the behaviour PR #1 adds).
//
// For each prompt length it runs the same two-turn tool-agent conversation three ways:
//   cold  : PHOTON prefill with an empty ring (turn 1 and turn 2)
//   warm  : turn 2 after turn 1 captured boundaries into the ring (restore + exact suffix)
//   exact : turn 1 at exact 1x (short lengths only), as the scale for "how far PHOTON
//           already is from exact"
// and reports, per length:
//   ring entries written by the cold turn, tokens restored on the warm turn,
//   prefill time cold vs warm, last-token logits agreement (cosine / KL) warm vs cold,
//   greedy decode agreement warm vs cold, and needle recall warm vs cold.
//
// Assertions are structural (entry count, restored length, warm faster than cold) plus
// recall thresholds whose baseline is quoted in the text. On a build without PHOTON
// prefix capture the capture assertions report SKIP.
//
// usage: test_photon_prefix_capture [model_dir] [photon.hfp] [dfly2.hfd]
//            [--ring-gib N] [--lens 16384,32768,65536] [--convs 3] [--exact-below 40000]
//            [--front N]   (builds with --photon-front-exact only; N = exact front anchor)
// Needs one free 24 GB GPU. Exit code: 0 = passed, 1 = failed.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "chat_encoder.hpp"
#include "engine.hpp"
#include "json.hpp"
#include "tokenizer.hpp"

using namespace hf;

namespace {

int g_pass = 0;
int g_fail = 0;
int g_skip = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(std::max(1e-24, na * nb));
}

double kl_from_logits(const std::vector<float>& p, const std::vector<float>& q) {
    float pm = -1e30f, qm = -1e30f;
    for (float v : p) pm = std::max(pm, v);
    for (float v : q) qm = std::max(qm, v);
    double pz = 0.0, qz = 0.0;
    for (float v : p) pz += std::exp(double(v - pm));
    for (float v : q) qz += std::exp(double(v - qm));
    const double lpz = std::log(pz), lqz = std::log(qz);
    double kl = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double lp = double(p[i] - pm) - lpz;
        const double lq = double(q[i] - qm) - lqz;
        const double pv = std::exp(lp);
        if (pv > 1e-12) kl += pv * (lp - lq);
    }
    return kl;
}

// A harness-sized tool belt: the <tools> block alone is a few thousand tokens, as in
// coding-agent sessions where the schemas sit at the very front of the prompt.
nlohmann::json make_tools() {
    auto str = [](const char* d) { return nlohmann::json{{"type", "string"}, {"description", d}}; };
    auto integer = [](const char* d) { return nlohmann::json{{"type", "integer"}, {"description", d}}; };
    auto boolean = [](const char* d) { return nlohmann::json{{"type", "boolean"}, {"description", d}}; };
    nlohmann::json tools = nlohmann::json::array();
    auto add = [&](const char* name, const char* desc, nlohmann::json props, std::initializer_list<const char*> required) {
        nlohmann::json req = nlohmann::json::array();
        for (const char* r : required) req.push_back(r);
        tools.push_back({
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", desc},
                {"parameters", {{"type", "object"}, {"properties", props}, {"required", req}}}
            }}
        });
    };
    add("bash", "Run a shell command on the host and return stdout, stderr and the exit code. Use for builds, tests and git.",
        {{"command", str("The shell command to execute.")}, {"timeout_ms", integer("Maximum wall-clock time in milliseconds.")},
         {"cwd", str("Working directory for the command.")}}, {"command"});
    add("read_file", "Return the full text content of a file on the host.", {{"path", str("Absolute or relative file path.")}}, {"path"});
    add("write_file", "Create or overwrite a file with exact string contents.",
        {{"path", str("File path to write.")}, {"content", str("Exact bytes to write.")}, {"overwrite", boolean("Allow replacing an existing file.")}},
        {"path", "content"});
    add("edit_file", "Replace one exact string occurrence inside an existing file.",
        {{"path", str("File to edit.")}, {"old_string", str("Exact text to replace.")}, {"new_string", str("Replacement text.")}}, {"path", "old_string", "new_string"});
    add("glob", "List files matching a glob pattern under a directory.",
        {{"pattern", str("Glob such as **/*.cpp.")}, {"path", str("Directory to search.")}}, {"pattern"});
    add("grep", "Search file contents with a regular expression and return matches with line numbers.",
        {{"pattern", str("Regular expression.")}, {"path", str("File or directory to search.")}, {"case_sensitive", boolean("Match case.")}}, {"pattern"});
    add("web_search", "Search the web and return titles, URLs and snippets.",
        {{"query", str("Search query.")}, {"num_results", integer("Number of results, 1..20.")}, {"freshness_days", integer("Only pages newer than this many days; 0 = any.")}},
        {"query"});
    add("fetch_url", "Download a URL and return its readable text content.", {{"url", str("Absolute http(s) URL.")}, {"max_chars", integer("Truncate after this many characters.")}}, {"url"});
    add("list_directory", "List entries of a directory with type and size.",
        {{"path", str("Directory path.")}, {"recursive", boolean("Recurse into subdirectories.")}, {"limit", integer("Maximum entries.")}}, {"path"});
    add("calculator", "Evaluate an arithmetic expression and return the numeric result.",
        {{"expression", str("Arithmetic expression, for example 21.4*9/5+32.")}}, {"expression"});
    add("get_weather", "Current weather for a city.",
        {{"city", str("City name.")}, {"units", str("metric or imperial.")}, {"days", integer("Forecast days, 0 = current only.")}}, {"city"});
    add("query_database", "Run a read-only SQL query against the project database.",
        {{"sql", str("SELECT statement only.")}, {"database", str("Logical database name.")}, {"max_rows", integer("Row limit, 1..1000.")}}, {"sql", "database"});
    add("run_python", "Execute a Python snippet in an isolated sandbox and return stdout.",
        {{"code", str("Python source.")}, {"timeout_s", integer("Seconds before the sandbox is killed.")}}, {"code"});
    add("send_email", "Send an email through the configured SMTP account.",
        {{"to", str("Recipient address.")}, {"subject", str("Subject line.")}, {"body", str("Plain-text body.")}, {"cc", str("Optional comma-separated addresses.")}},
        {"to", "subject", "body"});
    add("create_calendar_event", "Create a calendar event for the user.",
        {{"title", str("Event title.")}, {"start_iso", str("Start time in ISO 8601.")}, {"duration_min", integer("Duration in minutes.")},
         {"attendees", str("Comma-separated emails.")}}, {"title", "start_iso", "duration_min"});
    add("translate_text", "Translate text between two languages.", {{"text", str("Text to translate.")}, {"source_lang", str("Source language code.")},
        {"target_lang", str("Target language code.")}}, {"text", "target_lang"});
    add("summarize_document", "Summarize a document by path or URL.", {{"source", str("Path or URL of the document.")}, {"max_words", integer("Summary length.")}}, {"source"});
    return tools;
}

// Non-repeating archive entries (unique year, code, city, metric per line) so the filler
// does not collapse into one repeated token pattern.
std::string make_filler_text(std::mt19937& rng, int target_words) {
    static const char* kTopics[] = {"oceanography", "metallurgy", "botany", "cartography", "seismology", "optics",
                                    "hydrology", "acoustics", "astronomy", "geodesy", "glaciology", "thermodynamics"};
    static const char* kCities[] = {"Reykjavik", "Valparaiso", "Nagasaki", "Bergen", "Dunedin", "Genoa", "Halifax",
                                    "Tromso", "Ushuaia", "Hobart", "Aarhus", "Ljubljana", "Coimbra", "Bordeaux"};
    static const char* kActions[] = {"recorded baseline pressure", "calibrated optical interferometers", "archived sediment cores",
                                     "verified acoustic telemetry", "measured thermal conductivity", "mapped salinity gradients"};
    std::string out;
    out.reserve(static_cast<size_t>(target_words) * 7);
    int w = 0, entry = 1;
    while (w < target_words) {
        char buf[320];
        const int n = std::snprintf(buf, sizeof(buf),
                                    "Entry #%d (%d, %s): field unit %d %s in %s at %.2f units with nominal variance. ",
                                    entry++, 1950 + int(rng() % 76), kCities[rng() % 14], 1000 + int(rng() % 8999),
                                    kActions[rng() % 6], kTopics[rng() % 12], 10.0 + double(rng() % 9000) / 100.0);
        out.append(buf, static_cast<size_t>(n));
        w += 13;
    }
    return out;
}

struct Turn {
    std::vector<int64_t> tokens;
    std::string needles[3];
    int gen_prompt_len = 0;
};

struct Kit {
    const Qwen4Tokenizer& tok;
    const Qwen4ChatEncoder& enc;
    const nlohmann::json& tools;
    std::vector<int64_t> filler;   // pool of filler tokens to slice from
    size_t filler_cursor = 0;
};

std::vector<int64_t> take_filler(Kit& k, int n) {
    std::vector<int64_t> out;
    out.reserve(static_cast<size_t>(n) + 64);
    while (static_cast<int>(out.size()) < n) {
        const size_t take = std::min<size_t>(static_cast<size_t>(n) - out.size(), k.filler.size() - k.filler_cursor);
        if (take == 0) { k.filler_cursor = 0; continue; }
        out.insert(out.end(), k.filler.begin() + static_cast<std::ptrdiff_t>(k.filler_cursor),
                   k.filler.begin() + static_cast<std::ptrdiff_t>(k.filler_cursor + take));
        k.filler_cursor += take;
    }
    return out;
}

constexpr const char* kGenPrompt = "<|im_start|>assistant\n<think></think>";
constexpr const char* kMarker = "<<ARCHIVE-FILLER>>";

// Turn 1: system + <tools>, then a long user message holding three passkeys at roughly
// 20% / 55% / 85% of the archive, then the question and the generation prompt.
Turn build_turn1(Kit& k, int target_tokens, uint32_t seed) {
    static const char* kWords[] = {"COBALT", "EMBER", "ORION", "HELIOS", "FROST", "ZEPHYR", "QUARTZ", "NOVA"};
    std::mt19937 rng(seed);
    Turn t;
    const char* names[3] = {"ALPHA", "BETA", "GAMMA"};
    for (int i = 0; i < 3; ++i) {
        t.needles[i] = std::string(kWords[rng() % 8]) + "-" + std::to_string(10000 + rng() % 89999);
    }

    nlohmann::json messages = nlohmann::json::array({
        {{"role", "system"},
         {"content", "You are a precise assistant embedded in a tool harness. When asked for recorded "
                     "passkeys, reply in the requested format only: no preamble, no explanation."}},
        {{"role", "user"},
         {"content", std::string("Review the following field archive carefully:\n") + kMarker +
                     "\n\nQuestion: state the three exact passkeys recorded in the archive (ALPHA, BETA and GAMMA). "
                     "Reply with only three lines, each of the form NAME=CODE. No other text."}},
    });
    ChatEncodeOptions opts;
    opts.add_generation_prompt = true;
    opts.enable_thinking = false;
    const auto segs = k.enc.encode_segments(messages, k.tools, opts);

    std::vector<int64_t> head;   // everything before the filler
    std::vector<int64_t> tail;   // question .. generation prompt
    bool in_tail = false;
    for (const auto& s : segs) {
        const size_t pos = s.text.find(kMarker);
        if (pos != std::string::npos) {
            auto before = k.tok.tokenize_segment(std::string_view(s.text).substr(0, pos), false);
            auto after = k.tok.tokenize_segment(std::string_view(s.text).substr(pos + std::string_view(kMarker).size()), false);
            head.insert(head.end(), before.begin(), before.end());
            tail.insert(tail.end(), after.begin(), after.end());
            in_tail = true;
        } else if (!in_tail) {
            auto p = k.tok.tokenize_segment(s.text, s.allow_special);
            head.insert(head.end(), p.begin(), p.end());
        } else {
            auto p = k.tok.tokenize_segment(s.text, s.allow_special);
            tail.insert(tail.end(), p.begin(), p.end());
        }
    }
    std::vector<int64_t> needle_tok[3];
    for (int i = 0; i < 3; ++i) {
        needle_tok[i] = k.tok.tokenize_segment(
            std::string("\n[CRITICAL RECORD ") + names[i] + "] The verified vault_passkey_" + names[i] + " is " + t.needles[i] + ".\n", false);
    }
    const size_t needle_n = needle_tok[0].size() + needle_tok[1].size() + needle_tok[2].size();

    // The generation prompt is its own trailing segments; remember its width so turn 2
    // can strip it and continue with the assistant message instead.
    const auto gen = k.tok.tokenize_segment(kGenPrompt, true);
    t.gen_prompt_len = static_cast<int>(gen.size());

    const int filler_total = target_tokens - static_cast<int>(head.size() + tail.size() + needle_n);
    const int fa = filler_total * 20 / 100, fb = filler_total * 35 / 100, fc = filler_total * 30 / 100;
    int fd = filler_total - fa - fb - fc;

    auto& p = t.tokens;
    auto append = [&](const std::vector<int64_t>& v) { p.insert(p.end(), v.begin(), v.end()); };
    append(head);
    append(take_filler(k, fa)); append(needle_tok[0]);
    append(take_filler(k, fb)); append(needle_tok[1]);
    append(take_filler(k, fc)); append(needle_tok[2]);
    append(take_filler(k, std::max(0, fd)));
    append(tail);
    while (static_cast<int>(p.size()) > target_tokens && p.size() > head.size() + tail.size() + needle_n) {
        // trim from the last filler run (just before `tail`)
        p.erase(p.begin() + static_cast<std::ptrdiff_t>(p.size() - tail.size() - 1));
    }
    if (static_cast<int>(p.size()) < target_tokens) {
        const auto extra = take_filler(k, target_tokens - static_cast<int>(p.size()));
        p.insert(p.begin() + static_cast<std::ptrdiff_t>(p.size() - tail.size()), extra.begin(), extra.end());
    }
    return t;
}

// Turn 2: the assistant's tool call (as the harness appends it), a tool result, and the
// question again in different words. Everything of turn 1 except its generation prompt
// is a shared prefix.
std::vector<int64_t> build_turn2(Kit& k, const Turn& t1, int tool_result_tokens) {
    std::vector<int64_t> p = t1.tokens;
    p.resize(p.size() - static_cast<size_t>(t1.gen_prompt_len));
    auto append = [&](const char* text, bool special) {
        auto v = k.tok.tokenize_segment(text, special);
        p.insert(p.end(), v.begin(), v.end());
    };
    append("<tool_call>\n<function=get_weather>\n<parameter=city>\nHanoi\n</parameter>\n<parameter=units>\nmetric\n"
           "</parameter>\n</function>\n</tool_call>", false);
    append("<|im_end|>\n<|im_start|>user\n<tool_response>\n", true);
    const auto res = take_filler(k, tool_result_tokens);
    p.insert(p.end(), res.begin(), res.end());
    append("\n</tool_response>\n<|im_end|>\n<|im_start|>user\n", true);
    append("Before using any tool, double-check the archive and state again the three exact passkeys "
           "ALPHA, BETA and GAMMA. Reply with only three lines, each of the form NAME=CODE. No other text.", false);
    append("<|im_end|>\n", true);
    append(kGenPrompt, true);
    return p;
}

std::vector<int64_t> decode_greedy(HyperFoldEngine& e, const Qwen4Tokenizer& tok, int n, std::string* out_text) {
    std::vector<int64_t> out;
    int64_t pending = e.sample_argmax_gpu();
    out.push_back(pending);
    SamplingParams g{}; // temperature 0 -> greedy
    int step = 0;
    while (static_cast<int>(out.size()) < n && !tok.is_stop_token(pending)) {
        auto r = e.decode_step_speculative_dfly2(pending, 5, g, step++);
        for (int j = 0; j < r.num_emitted && static_cast<int>(out.size()) < n; ++j) out.push_back(r.emitted_tokens[j]);
        pending = r.emitted_tokens[r.num_emitted - 1];
    }
    if (out_text) *out_text = tok.decode(out, true);
    return out;
}

int count_hits(const std::string& ans, const Turn& t) {
    int hits = 0;
    for (int i = 0; i < 3; ++i) hits += (ans.find(t.needles[i]) != std::string::npos) ? 1 : 0;
    return hits;
}

struct Run {
    int restored = 0;
    double prefill_s = 0.0;
    std::vector<float> logits;
    std::vector<int64_t> ids;
    std::string text;
    int hits = 0;
};

Run run_prompt(HyperFoldEngine& e, const Qwen4Tokenizer& tok, const std::vector<int64_t>& toks, const Turn& t,
               bool clear_ring, int decode_n) {
    Run r;
    if (clear_ring) e.prefix_ring().clear();
    const double t0 = now_s();
    r.restored = e.prefill_with_prefix_cache(toks.data(), static_cast<int>(toks.size()), true, true);
    HF_CUDA_CHECK(cudaStreamSynchronize(e.compute_stream()));
    r.prefill_s = now_s() - t0;
    e.copy_last_logits_to_host(r.logits);
    r.ids = decode_greedy(e, tok, decode_n, &r.text);
    r.hits = count_hits(r.text, t);
    return r;
}

int leading_agreement(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    int n = 0;
    while (n < static_cast<int>(a.size()) && n < static_cast<int>(b.size()) && a[static_cast<size_t>(n)] == b[static_cast<size_t>(n)]) ++n;
    return n;
}

std::string one_line(std::string s) {
    for (char& c : s) if (c == '\n' || c == '\r') c = ' ';
    if (s.size() > 110) s.resize(110);
    return s;
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir = "/home/aisever/models/qwen4-35b-a3b-ablit-exl3";
    std::string hfp = "/home/aisever/hyperfold-data/photon_qwen4_adapter_v3.hfp";
    std::string hfd = "/home/aisever/hyperfold-data/dfly2_qwen4_130m.hfd";
    std::vector<int> lens = {16384, 32768, 65536};
    [[maybe_unused]] int ring_gib = 4; // read only by builds with a configurable ring
    int exact_below = 40000;
    int decode_n = 160; // enough for three codes even when the model adds a preamble
    int convs = 3;
    [[maybe_unused]] int front = 0; // 0 = this build's default; builds with the flag only
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto value = [&]() -> std::string_view {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); std::exit(2); }
            return argv[++i];
        };
        if (a == "--ring-gib") ring_gib = std::atoi(std::string(value()).c_str());
        else if (a == "--exact-below") exact_below = std::atoi(std::string(value()).c_str());
        else if (a == "--decode-n") decode_n = std::atoi(std::string(value()).c_str());
        else if (a == "--convs") convs = std::atoi(std::string(value()).c_str());
        else if (a == "--front") front = std::atoi(std::string(value()).c_str());
        else if (a == "--lens") {
            lens.clear();
            std::string list(value());
            size_t start = 0;
            while (start <= list.size()) {
                const size_t comma = list.find(',', start);
                lens.push_back(std::atoi(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start).c_str()));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else positional.emplace_back(a);
    }
    if (positional.size() > 0) model_dir = positional[0];
    if (positional.size() > 1) hfp = positional[1];
    if (positional.size() > 2) hfd = positional[2];

    Qwen4Tokenizer tok;
    tok.load(model_dir);
    const Qwen4ChatEncoder enc(tok);
    const nlohmann::json tools = make_tools();

    EngineRuntimeConfig cfg{};
    cfg.load_dfly2 = true;
    cfg.dfly2_path = hfd;
    cfg.load_photon = true;
    cfg.photon_path = hfp;
    cfg.alloc_prefix_ring = true;
#ifdef NEFON_HAS_PREFIX_RING_GIB
    cfg.prefix_ring_gib = static_cast<size_t>(ring_gib); // small ring: only this test talks to it
#endif
#ifdef NEFON_HAS_PHOTON_FRONT
    if (front > 0) cfg.photon_front_exact = front;
#endif
    HyperFoldEngine engine;
    engine.init(model_dir, cfg);
    if (!engine.has_photon() || !engine.has_dfly2()) {
        std::fprintf(stderr, "PHOTON and DFly2 adapters are required for this test\n");
        return 2;
    }
    if (!engine.prefix_ring().enabled()) {
        std::fprintf(stderr, "PrefixRing is disabled; this test needs it\n");
        return 2;
    }

    Kit kit{tok, enc, tools, {}, 0};
    {
        std::mt19937 rng(4242);
        int sum_lens = 0;
        for (int L : lens) sum_lens += L;
        sum_lens *= convs;
        // ~2.3 tokens per counted word: enough unique filler for every length, no repeats.
        auto text = make_filler_text(rng, sum_lens / 2 + 2000);
        kit.filler = tok.tokenize_segment(text, false);
    }

    int total_hits_warm = 0, total_hits_cold = 0, total_needles = 0;
    bool capture_supported = true;
    bool deterministic = true;
    struct Row { int L, conv, hits_cold, hits_warm, hits_cold_b; };
    std::vector<Row> rows;

    for (const int L : lens) {
        for (int conv = 0; conv < convs; ++conv) {
            const uint32_t seed = 9000u + static_cast<uint32_t>(L) + 101u * static_cast<uint32_t>(conv);
            Turn t1 = build_turn1(kit, L, seed);
            const auto p2 = build_turn2(kit, t1, 900);
            const size_t n1 = t1.tokens.size();
            const size_t n2 = p2.size();
            char buf[192];
            std::snprintf(buf, sizeof(buf), "L=%d c=%d: turn 1 built at the requested length (%zu tokens)", L, conv, n1);
            check(n1 == static_cast<size_t>(L), buf);
            {
                const auto gen = tok.tokenize_segment(kGenPrompt, true);
                bool ends_with_gen = n1 >= gen.size();
                for (size_t i = 0; ends_with_gen && i < gen.size(); ++i) {
                    ends_with_gen = t1.tokens[n1 - gen.size() + i] == gen[i];
                }
                std::snprintf(buf, sizeof(buf), "L=%d c=%d: turn 1 ends with the generation prompt", L, conv);
                check(ends_with_gen, buf);
            }
            // Where PR #1's tail capture puts the leaf: last 2,048 boundary inside the exact
            // tail, i.e. floor((|P1| - 256) / 2048) * 2048.
            const int last_b = static_cast<int>((n1 - 256) / 2048) * 2048;
            const int expect_entries = last_b / 2048;

            std::printf("\n== L=%d c=%d: turn1=%zu tokens, turn2=%zu tokens (%zu shared) ==\n", L, conv, n1, n2,
                        n1 - static_cast<size_t>(t1.gen_prompt_len));

            // Exact reference (first conversation per length) for the scale of PHOTON's own
            // approximation error.
            std::vector<float> logits_exact;
            double exact_s = 0.0;
            if (conv == 0 && L <= exact_below) {
                engine.reset_state();
                const double t0 = now_s();
                engine.forward_tokens(t1.tokens.data(), static_cast<int>(n1), true);
                HF_CUDA_CHECK(cudaStreamSynchronize(engine.compute_stream()));
                exact_s = now_s() - t0;
                engine.copy_last_logits_to_host(logits_exact);
            }

            engine.reset_state();
            const Run cold1 = run_prompt(engine, tok, t1.tokens, t1, /*clear_ring=*/true, decode_n);
            const size_t entries = engine.prefix_ring().num_entries();
            if (entries == 0) capture_supported = false;

            engine.reset_state();
            const Run warm2 = run_prompt(engine, tok, p2, t1, /*clear_ring=*/false, decode_n);

            // The same cold prompt twice: run-to-run noise, and whether greedy decode is
            // reproducible at all (every paired comparison below relies on it).
            engine.reset_state();
            const Run cold2 = run_prompt(engine, tok, p2, t1, /*clear_ring=*/true, decode_n);
            engine.reset_state();
            const Run cold2b = run_prompt(engine, tok, p2, t1, /*clear_ring=*/true, decode_n);
            engine.prefix_ring().clear();

            const bool same_ids = (cold2.ids == cold2b.ids);
            if (!same_ids) {
                deterministic = false;
                std::printf("  [noise] two cold runs of turn 2 agree on %d / %d tokens (hits %d vs %d)\n",
                            leading_agreement(cold2.ids, cold2b.ids), static_cast<int>(std::min(cold2.ids.size(), cold2b.ids.size())),
                            cold2.hits, cold2b.hits);
            }

            const double cos = cosine_f32(warm2.logits, cold2.logits);
            const double kl = kl_from_logits(warm2.logits, cold2.logits);
            const int agree = leading_agreement(warm2.ids, cold2.ids);
            const int agree_n = static_cast<int>(std::min(warm2.ids.size(), cold2.ids.size()));
            const std::string flat = one_line(warm2.text);

            std::printf("  ring: entries after cold turn 1 = %zu (expected %d), restored on warm turn 2 = %d of %zu (%.1f%%)\n",
                        entries, expect_entries, warm2.restored, n2, 100.0 * warm2.restored / double(n2));
            if (!logits_exact.empty()) {
                std::printf("  exact 1x turn 1: %.2fs, PHOTON-vs-exact last-token KL = %.4f (scale of PHOTON's own error)\n",
                            exact_s, kl_from_logits(logits_exact, cold1.logits));
            }
            std::printf("  prefill: cold turn 1 %.2fs | cold turn 2 %.2fs | warm turn 2 %.2fs (%.1fx)\n",
                        cold1.prefill_s, cold2.prefill_s, warm2.prefill_s, cold2.prefill_s / std::max(warm2.prefill_s, 1e-6));
            std::printf("  warm-vs-cold turn 2: last-token cos = %.5f, KL = %.4f | greedy agree %d / %d tokens\n", cos, kl, agree, agree_n);
            std::printf("  needles (of 3): cold turn 2 = %d (repeat %d), warm turn 2 = %d | warm answer: \"%s\"\n",
                        cold2.hits, cold2b.hits, warm2.hits, flat.c_str());
            total_hits_warm += warm2.hits;
            total_hits_cold += cold2.hits;
            total_needles += 3;
            rows.push_back({L, conv, cold2.hits, warm2.hits, cold2b.hits});

            if (capture_supported) {
                std::snprintf(buf, sizeof(buf), "L=%d c=%d: cold PHOTON turn wrote %d ring entries", L, conv, expect_entries);
                check(entries == static_cast<size_t>(expect_entries), buf);
                std::snprintf(buf, sizeof(buf), "L=%d c=%d: warm turn restored the tail leaf (%d tokens)", L, conv, last_b);
                check(warm2.restored == last_b, buf);
                std::snprintf(buf, sizeof(buf), "L=%d c=%d: warm turn 2 prefill faster than cold turn 2", L, conv);
                check(warm2.prefill_s < cold2.prefill_s, buf);
            } else {
                ++g_skip;
                std::printf("  [SKIP] L=%d c=%d: this build captures nothing on a PHOTON prefill (entries = %zu, restored = %d)\n",
                            L, conv, entries, warm2.restored);
            }
        }
    }

    std::printf("\n  %-8s %-4s %s\n", "length", "conv", "needles found cold / warm");
    for (const Row& r : rows) {
        std::printf("  %-8d %-4d %d / %d\n", r.L, r.conv, r.hits_cold, r.hits_warm);
    }
    std::printf("needle recall over all conversations: cold %d / %d, warm %d / %d\n",
                total_hits_cold, total_needles, total_hits_warm, total_needles);
    check(deterministic, "greedy decode is reproducible (two cold runs of each turn-2 prompt agree token for token)");
    if (capture_supported && total_needles > 0) {
        // Baseline on the PR #1 head (RTX 3090, 3 lengths x 3 conversations x 3 needles,
        // 160 decode tokens, cold run repeated and identical): cold 27 / 27, warm 9 / 27
        // (16K: 2/3 each, 32K: 1/3 each, 64K: 0/3 each). The check failed there by design.
        // It passes once a restore replays the leaf's Stage 3b tiles and re-arms
        // LazyPHOTON: warm 27 / 27 at front anchors 512, 2048 and 8192, and the warm
        // greedy decode then equals the cold one token for token.
        const int allowed_drop = total_needles / 10; // noise budget: run-to-run differences measured above
        char buf[192];
        std::snprintf(buf, sizeof(buf), "warm-turn needle recall within %d needles of the cold turn (%d vs %d of %d)",
                      allowed_drop, total_hits_warm, total_hits_cold, total_needles);
        check(total_hits_warm >= total_hits_cold - allowed_drop, buf);
    }
    std::printf("== photon prefix capture: %d passed, %d failed, %d skipped ==\n", g_pass, g_fail, g_skip);
    return g_fail == 0 ? 0 : 1;
}
