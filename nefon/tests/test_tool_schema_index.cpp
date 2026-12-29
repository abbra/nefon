// CPU regression tests for clean-room atomic tool-schema parser, [Tool Directory] builder,
// and BM25+MMR schema selection (tool_schema_index.hpp).

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "tool_schema_index.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", name);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", name);
    }
}

} // namespace

int main() {
    std::printf("=== Atomic Tool Schema Index Regression Tests ===\n");

    // 1. XML <tools> wrapper containing 25 OpenAI/MCP JSON schemas (including nested braces & escaped quotes)
    {
        std::string prompt = "<|im_start|>system\nYou are a helpful coding assistant.\n<tools>\n";
        for (int i = 0; i < 20; ++i) {
            prompt += "{\"type\":\"function\",\"function\":{\"name\":\"noop_tool_" + std::to_string(i) +
                      "\",\"description\":\"Performs unrelated telemetry task #" + std::to_string(i) +
                      " with escaped \\\"braces { }\\\" inside string.\",\"parameters\":{\"type\":\"object\","
                      "\"properties\":{\"metric_id\":{\"type\":\"string\"}}}}}\n";
        }
        prompt += "{\"type\":\"function\",\"function\":{\"name\":\"gitApplyPatch\","
                  "\"description\":\"Applies a unified git diff patch to repository files with dry-run verification.\","
                  "\"parameters\":{\"type\":\"object\",\"properties\":{\"patch_body\":{\"type\":\"string\"},"
                  "\"strip_level\":{\"type\":\"integer\"}},\"required\":[\"patch_body\"]}}}\n";
        prompt += "{\"name\":\"postgresQueryRunner\",\"description\":\"Execute read-only SQL queries against PostgreSQL.\","
                  "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"sql\":{\"type\":\"string\"},"
                  "\"timeout_ms\":{\"type\":\"integer\"}}}}\n";
        prompt += "</tools>\n<|im_end|>\n";
        // Add long filler to simulate a 12K-token conversation
        for (int i = 0; i < 120; ++i) {
            prompt += "Background context paragraph about unrelated build logs and compiler warnings line " +
                      std::to_string(i) + ".\n";
        }
        prompt += "<|im_start|>user\nPlease apply this git_diff patch using strip_level 1 and also run a read-only PostgreSQL query.<|im_end|>\n";

        const auto schemas = hf::extract_tool_schemas_from_text(prompt);
        check(schemas.size() == 22, "parses all 22 atomic JSON tool schemas inside <tools> (incl. nested braces & escaped quotes)");

        const std::string dir = hf::format_tool_directory(schemas, 600);
        check(dir.find("Available tools:") == 0, "tool directory starts with header");
        check(dir.size() <= 600, "tool directory strictly obeys max_chars budget");

        const auto picked = hf::select_relevant_tool_schemas(
            schemas, prompt, "apply git_diff patch with strip_level and run read-only PostgreSQL SQL query", 3);
        bool found_git = false, found_pg = false;
        for (int idx : picked) {
            if (schemas[idx].name == "gitApplyPatch") found_git = true;
            if (schemas[idx].name == "postgresQueryRunner") found_pg = true;
        }
        check(found_git, "selects camelCase `gitApplyPatch` schema for `git_diff` / `strip_level` query");
        check(found_pg, "selects MCP `postgresQueryRunner` schema for PostgreSQL SQL query");

        // Exact token mapping & pin ranges past front_exact=512
        const int fake_total_tokens = static_cast<int>(prompt.size() / 4);
        const auto pin_ranges = hf::build_atomic_tool_pin_ranges(prompt, fake_total_tokens, /*front_exact=*/512, 3, 2048);
        check(!pin_ranges.empty(), "build_atomic_tool_pin_ranges returns atomic pin ranges for overflowing tool schemas");
        bool all_past_front = true;
        for (const auto& iv : pin_ranges) {
            if (iv.first < 512 || iv.second <= iv.first || iv.second > fake_total_tokens) all_past_front = false;
        }
        check(all_past_front, "all pinned tool ranges lie cleanly in [front_exact, total_tokens]");
    }

    // 2. XML `<function=name>` format (Qwen3.5/Qwen4 native template style)
    {
        std::string xml_prompt =
            "<tools>\n"
            "<function=read_workspace_file>\n<description>Read lines from a local file path.</description>\n"
            "<parameter=path>Absolute file path</parameter>\n</function>\n"
            "<function=run_pytest_suite>\n<description>Execute pytest unit tests.</description>\n"
            "<parameter=target>Test module</parameter>\n</function>\n"
            "</tools>\n";
        const auto schemas = hf::extract_tool_schemas_from_text(xml_prompt);
        check(schemas.size() == 2, "parses XML <function=name> tool entries atomically");
        check(schemas.size() == 2 && schemas[0].name == "read_workspace_file" && schemas[1].name == "run_pytest_suite",
              "extracts exact tool names from <function=name> blocks");
    }

    // 3. Gemini `function_declarations` JSON array without XML wrapper
    {
        std::string gem_prompt =
            "System instructions:\n{\"function_declarations\":["
            "{\"name\":\"fetch_weather\",\"description\":\"Get weather forecast\",\"parameters\":{\"type\":\"object\"}},"
            "{\"name\":\"create_ticket\",\"description\":\"Create Jira issue\",\"parameters\":{\"type\":\"object\"}}"
            "]}\n";
        const auto schemas = hf::extract_tool_schemas_from_text(gem_prompt);
        check(schemas.size() == 2 && schemas[0].name == "fetch_weather" && schemas[1].name == "create_ticket",
              "parses Gemini function_declarations without XML wrapper");
    }

    // 4. Token-array exact decode_one mapping test
    {
        std::vector<std::string> vocab;
        std::vector<int64_t> toks;
        auto push_str = [&](const std::string& s) {
            for (size_t i = 0; i < s.size(); i += 8) {
                toks.push_back(static_cast<int64_t>(vocab.size()));
                vocab.push_back(s.substr(i, 8));
            }
        };
        push_str("System header padding ");
        for (int i = 0; i < 60; ++i) push_str("rules and policies line ");
        push_str("<tools>\n");
        for (int i = 0; i < 15; ++i) {
            push_str("{\"name\":\"dummy_tool_" + std::to_string(i) +
                     "\",\"description\":\"Unrelated helper\",\"inputSchema\":{\"type\":\"object\"}}\n");
        }
        const int target_tok_start = static_cast<int>(toks.size());
        push_str("{\"name\":\"deployK8sManifest\",\"description\":\"Apply Kubernetes YAML manifest to cluster.\","
                 "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"namespace\":{\"type\":\"string\"}}}}\n");
        const int target_tok_end = static_cast<int>(toks.size());
        push_str("</tools>\n");
        for (int i = 0; i < 120; ++i) push_str("middle conversation history text chunk ");
        push_str("User: please deploy the k8s_manifest YAML into the staging namespace.");

        const auto ranges = hf::build_atomic_tool_pin_ranges_from_tokens(
            toks.data(), static_cast<int>(toks.size()),
            [&](int64_t id) -> std::string { return vocab[static_cast<size_t>(id)]; },
            /*front_exact_tokens=*/128, /*max_schemas=*/2, /*max_pin_tokens=*/512);
        bool covers_target = false;
        for (const auto& iv : ranges) {
            if (iv.first <= target_tok_start && iv.second >= target_tok_end) covers_target = true;
        }
        check(covers_target, "token-level atomic pinning covers exact [tok_begin, tok_end) of deployK8sManifest");
    }

    // 5. Non-tool normal prompt exits empty immediately
    {
        const std::string plain(8192, 'a');
        const auto schemas = hf::extract_tool_schemas_from_text(plain);
        check(schemas.empty(), "plain non-tool prompt returns empty schema list");
    }

    // 6. Muse-Glimmer `// Function schemas` format placed after a long (>2K tok) system prompt
    {
        std::vector<std::string> vocab;
        std::vector<int64_t> toks;
        auto push_str = [&](const std::string& s) {
            for (size_t i = 0; i < s.size(); i += 8) {
                toks.push_back(static_cast<int64_t>(vocab.size()));
                vocab.push_back(s.substr(i, 8));
            }
        };
        push_str("System instructions header ");
        for (int i = 0; i < 700; ++i) push_str("policy guideline clause "); // >2100 tokens
        push_str("\n// Function schemas\n");
        const int bash_tok_start = static_cast<int>(toks.size());
        push_str("bash(\"Run a shell command in the workspace\"): {\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}\n");
        const int bash_tok_end = static_cast<int>(toks.size());
        push_str("read(\"Read a file from disk\"): {\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}\n");
        push_str("edit(\"Edit an existing file\"): {\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}\n");
        push_str("Here are examples of how to call functions\n");
        for (int i = 0; i < 300; ++i) push_str("long conversation history message ");
        push_str("User: please run a shell command using bash to check git status.");

        std::string full_text;
        for (const auto& piece : vocab) full_text += piece;
        const auto schemas = hf::extract_tool_schemas_from_text(full_text);
        check(schemas.size() == 3 && schemas[0].name == "bash" && schemas[1].name == "read" && schemas[2].name == "edit",
              "parses Muse-Glimmer `// Function schemas` entries atomically");

        const auto ranges = hf::build_atomic_tool_pin_ranges_from_tokens(
            toks.data(), static_cast<int>(toks.size()),
            [&](int64_t id) -> std::string { return vocab[static_cast<size_t>(id)]; },
            /*front_exact_tokens=*/512, /*max_schemas=*/32, /*max_pin_tokens=*/4096);
        bool covers_bash = false;
        for (const auto& iv : ranges) {
            if (iv.first <= bash_tok_start && iv.second >= bash_tok_end) covers_bash = true;
        }
        check(covers_bash, "Muse-Glimmer `// Function schemas` past 2K tokens is detected and pinned atomically");

        const std::string recall_blk = hf::format_muse_glimmer_tool_recall_block(schemas, full_text, 1200);
        check(recall_blk.find("<|start|>system<|message|>") == 0 &&
                  recall_blk.find("<|eot|>") != std::string::npos &&
                  recall_blk.find("// Function schemas") != std::string::npos &&
                  recall_blk.find("bash") != std::string::npos &&
                  recall_blk.find("# Valid recipients:") != std::string::npos,
              "format_muse_glimmer_tool_recall_block emits system-framed protocol + schemas + recipients");
    }

    // 7. Muse-Glimmer `// Function schemas` placed after a 15K-token OMP-scale system prompt
    {
        std::vector<std::string> vocab;
        std::vector<int64_t> toks;
        auto push_str = [&](const std::string& s) {
            for (size_t i = 0; i < s.size(); i += 8) {
                toks.push_back(static_cast<int64_t>(vocab.size()));
                vocab.push_back(s.substr(i, 8));
            }
        };
        push_str("<|start|>system<|message|>You are OMP coding agent.\n");
        for (int i = 0; i < 5000; ++i) push_str("guideline rule clause text "); // ~17K tokens
        push_str("\n// Function schemas\n");
        const int bash_start = static_cast<int>(toks.size());
        push_str("bash(\"Run shell\"): {\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}\n");
        const int bash_end = static_cast<int>(toks.size());
        push_str("Here are examples of how to call functions\n<|eot|>");
        for (int i = 0; i < 100; ++i) push_str("user turn conversation text ");

        const auto ranges = hf::build_atomic_tool_pin_ranges_from_tokens(
            toks.data(), static_cast<int>(toks.size()),
            [&](int64_t id) -> std::string { return vocab[static_cast<size_t>(id)]; },
            /*front_exact_tokens=*/512, /*max_schemas=*/32, /*max_pin_tokens=*/4096);
        bool found = false;
        for (const auto& iv : ranges) {
            if (iv.first <= bash_start && iv.second >= bash_end) found = true;
        }
        check(found, "detects and pins `// Function schemas` even after a 15K+ token system prompt");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
