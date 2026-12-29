#pragma once

#include <json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hf {
namespace dsv41 {

struct Dsv41ToolLoopState {
    std::unordered_set<std::string> blocked_sigs; // read-only (name, canonical_args) already run >= 2x since last mutation
    int trailing_readonly_calls = 0;

    static bool is_mutating_bash(const std::string& cmd_raw) {
        std::string s;
        s.reserve(cmd_raw.size());
        for (unsigned char c : cmd_raw) s.push_back(static_cast<char>(std::tolower(c)));
        static const char* kMutTokens[] = {
            ">", ">>", "tee ", "sed -i", "perl -pi", "rm ", "mv ", "cp ", "mkdir ",
            "touch ", "chmod ", "chown ", "ln ", "git commit", "git add", "git checkout",
            "git reset", "git apply", "git stash", "patch ", "pip install", "npm install",
            "cargo add", "apt ", "systemctl ", "kill ", "pkill ", "dd ", "truncate "
        };
        for (const char* tok : kMutTokens) {
            if (s.find(tok) != std::string::npos) return true;
        }
        return false;
    }

    template <typename JsonT>
    static bool is_readonly_tool(const std::string& name_raw, const JsonT& args_obj) {
        std::string n;
        n.reserve(name_raw.size());
        for (unsigned char c : name_raw) n.push_back(static_cast<char>(std::tolower(c)));
        static const char* kMutNames[] = {
            "write_file", "edit_file", "str_replace", "replace_file_content",
            "multi_replace_file_content", "apply_patch", "patch_file", "delete_file",
            "remove_file", "create_file", "move_file", "rename_file", "mkdir",
            "write_to_file", "notebook_edit"
        };
        for (const char* m : kMutNames) {
            if (n == m) return false;
        }
        static const char* kRoNames[] = {
            "read_file", "view_file", "view_file_outline", "view_code_item",
            "grep_search", "grep", "ripgrep", "rg", "glob", "find_by_name",
            "find_files", "list_dir", "ls", "search", "cat", "stat",
            "git_status", "git_diff", "git_log", "read", "inspect"
        };
        for (const char* r : kRoNames) {
            if (n == r) return true;
        }
        if (n == "bash" || n == "run_command" || n == "shell" || n == "exec") {
            std::string cmd;
            if (args_obj.is_object()) {
                if (args_obj.contains("command") && args_obj["command"].is_string()) cmd = args_obj["command"].template get<std::string>();
                else if (args_obj.contains("cmd") && args_obj["cmd"].is_string()) cmd = args_obj["cmd"].template get<std::string>();
            }
            if (cmd.empty()) return false;
            return !is_mutating_bash(cmd);
        }
        return false;
    }

    static std::string canonical_sig(const std::string& name_raw, const std::string& args_json_str) {
        std::string n;
        n.reserve(name_raw.size());
        for (unsigned char c : name_raw) n.push_back(static_cast<char>(std::tolower(c)));
        try {
            nlohmann::json parsed = nlohmann::json::parse(args_json_str);
            return n + "|" + parsed.dump();
        } catch (...) {
            std::string trimmed = args_json_str;
            trimmed.erase(std::remove_if(trimmed.begin(), trimmed.end(),
                [](unsigned char c) { return std::isspace(c) != 0; }), trimmed.end());
            return n + "|" + trimmed;
        }
    }

    template <typename JsonT>
    static Dsv41ToolLoopState analyze_openai_messages(const JsonT& messages) {
        Dsv41ToolLoopState st;
        if (!messages.is_array() || messages.empty()) return st;

        std::unordered_map<std::string, int> counts;
        // Walk backwards through trailing assistant/tool turns until last user turn or mutating tool call
        for (int i = static_cast<int>(messages.size()) - 1; i >= 0; --i) {
            const auto& msg = messages[static_cast<size_t>(i)];
            if (!msg.is_object()) continue;
            const std::string role = msg.value("role", "");
            if (role == "tool") continue;
            if (role == "user" || role == "system") break;
            if (role != "assistant") break;

            if (!msg.contains("tool_calls") || !msg["tool_calls"].is_array() || msg["tool_calls"].empty()) {
                break;
            }
            bool saw_mutation = false;
            for (const auto& tc : msg["tool_calls"]) {
                if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
                const auto& fn = tc["function"];
                const std::string name = fn.value("name", "");
                std::string args_str = "{}";
                JsonT args_obj = JsonT::object();
                if (fn.contains("arguments")) {
                    if (fn["arguments"].is_string()) {
                        args_str = fn["arguments"].template get<std::string>();
                        try { args_obj = JsonT::parse(args_str); } catch (...) {}
                    } else {
                        args_obj = fn["arguments"];
                        args_str = args_obj.dump();
                    }
                }
                if (!is_readonly_tool(name, args_obj)) {
                    saw_mutation = true;
                    break;
                }
                const std::string sig = canonical_sig(name, args_str);
                ++counts[sig];
                ++st.trailing_readonly_calls;
            }
            if (saw_mutation) break;
        }
        for (const auto& kv : counts) {
            if (kv.second >= 2) st.blocked_sigs.insert(kv.first);
        }
        return st;
    }

    template <typename ToolCallT>
    bool all_calls_blocked(const std::vector<ToolCallT>& calls) const {
        if (calls.empty() || blocked_sigs.empty()) return false;
        for (const auto& c : calls) {
            const std::string sig = canonical_sig(c.name, c.arguments_json);
            if (blocked_sigs.find(sig) == blocked_sigs.end()) return false;
        }
        return true;
    }
};

class Dsv41LoopGuard {
public:
    enum class Action {
        None = 0,
        ForceCloseThink = 1,
        ForceStop = 2
    };

    static bool default_enabled() {
        const char* env = std::getenv("NEFON_DSV41_LOOP_GUARD");
        if (env && env[0] == '0' && env[1] == '\0') return false;
        return true;
    }

    void init(bool enabled, bool started_in_thinking, int32_t think_end_tok) {
        enabled_ = enabled;
        think_closed_ = !started_in_thinking;
        think_end_tok_ = think_end_tok;
        think_toks_ = 0;
        post_toks_ = 0;
        think_loop_triggered_ = false;
        tail_loop_triggered_ = false;
        think_ring_.clear();
        think_ngram_hashes_.clear();
        think_ngram_counts_.clear();
        post_ring_.clear();
        post_tail_text_.clear();
        in_dsml_call_ = false;
        in_song_chorus_ = false;
        cur_clause_.clear();
        clause_ring_.clear();
        clause_counts_.clear();
        tail_text_.clear();
        hesitation_positions_.clear();
    }

    bool enabled() const { return enabled_; }
    bool think_closed() const { return think_closed_; }
    bool think_loop_triggered() const { return think_loop_triggered_; }
    bool tail_loop_triggered() const { return tail_loop_triggered_; }

    void mark_think_closed() {
        if (!think_closed_) {
            think_closed_ = true;
            clear_think_state();
        }
    }

    Action observe(int32_t tok, const std::string& piece) {
        if (!enabled_) return Action::None;

        if (!think_closed_) {
            if (think_end_tok_ >= 0 && tok == think_end_tok_) {
                think_closed_ = true;
                clear_think_state();
                return Action::None;
            }
            ++think_toks_;

            // Guard A1: Rolling 8-gram cycle inside 512-token <think> window
            if (observe_ngram(tok, kThinkNgram, kThinkWindow, think_ring_, think_ngram_hashes_, think_ngram_counts_) >= kThinkNgramLimit
                && think_toks_ >= 48) {
                think_closed_ = true;
                think_loop_triggered_ = true;
                clear_think_state();
                return Action::ForceCloseThink;
            }

            // Guard A2: Repeated normalized clause (>= 24 chars, >= 3 occurrences in last 64 clauses)
            if (observe_clauses(piece)) {
                think_closed_ = true;
                think_loop_triggered_ = true;
                clear_think_state();
                return Action::ForceCloseThink;
            }

            // Guard A3: Self-doubt hesitation spiral (>= 8 hesitation triggers in 384-token window after >= 256 think toks)
            if (observe_hesitation(piece)) {
                think_closed_ = true;
                think_loop_triggered_ = true;
                clear_think_state();
                return Action::ForceCloseThink;
            }
            return Action::None;
        }

        // Guard C: Post-</think> exact contiguous periodic tail loop.
        // Uses strict back-to-back periodicity (NOT non-contiguous n-gram counts) so structured
        // code, test tables, HTML/JSON rows, and diffs with shared boilerplate never false-trigger.
        ++post_toks_;
        update_dsml_state(piece);
        post_ring_.push_back(tok);
        if (post_ring_.size() > kPostRingCap) post_ring_.pop_front();
        const int min_reps = (in_dsml_call_ || in_song_chorus_) ? kDsmlMinRepeats : kPostMinRepeats;
        const size_t min_span = in_dsml_call_ ? kDsmlMinContigToks : (in_song_chorus_ ? 256 : kPostMinContigToks);
        if (post_ring_.size() >= min_span && has_contiguous_period_loop(min_reps, min_span)) {
            tail_loop_triggered_ = true;
            return Action::ForceStop;
        }
        return Action::None;
    }

private:
    static constexpr size_t kThinkNgram = 8;
    static constexpr size_t kThinkWindow = 512;
    static constexpr int kThinkNgramLimit = 5;

    static constexpr size_t kClauseWindow = 64;
    static constexpr size_t kClauseMinLen = 24;
    static constexpr int kClauseLimit = 3;

    static constexpr int kHesitationWindow = 384;
    static constexpr int kHesitationLimit = 8;
    static constexpr int kHesitationMinThinkToks = 256;

    static constexpr size_t kPostRingCap = 1024;
    static constexpr size_t kPostMaxPeriod = 64;
    static constexpr int kPostMinRepeats = 6;
    static constexpr size_t kPostMinContigToks = 128;
    static constexpr int kDsmlMinRepeats = 12;
    static constexpr size_t kDsmlMinContigToks = 384;

    bool enabled_ = false;
    bool think_closed_ = true;
    int32_t think_end_tok_ = -1;
    int think_toks_ = 0;
    int post_toks_ = 0;
    bool think_loop_triggered_ = false;
    bool tail_loop_triggered_ = false;

    std::deque<int32_t> think_ring_;
    std::deque<uint64_t> think_ngram_hashes_;
    std::unordered_map<uint64_t, int> think_ngram_counts_;

    std::deque<int32_t> post_ring_;
    std::string post_tail_text_;
    bool in_dsml_call_ = false;
    bool in_song_chorus_ = false;

    std::string cur_clause_;
    std::deque<std::string> clause_ring_;
    std::unordered_map<std::string, int> clause_counts_;

    std::string tail_text_;
    std::deque<int> hesitation_positions_;

    void clear_think_state() {
        think_ring_.clear();
        think_ngram_hashes_.clear();
        think_ngram_counts_.clear();
        cur_clause_.clear();
        clause_ring_.clear();
        clause_counts_.clear();
        tail_text_.clear();
        hesitation_positions_.clear();
    }

    static uint64_t hash_tail(const std::deque<int32_t>& ring, size_t n) {
        uint64_t h = 0xCBF29CE484222325ULL;
        const size_t start = ring.size() - n;
        for (size_t i = start; i < ring.size(); ++i) {
            uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(ring[i]));
            h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    static int observe_ngram(
        int32_t tok, size_t n, size_t max_win,
        std::deque<int32_t>& ring,
        std::deque<uint64_t>& hashes,
        std::unordered_map<uint64_t, int>& counts
    ) {
        ring.push_back(tok);
        if (ring.size() > max_win) ring.pop_front();
        if (ring.size() < n) return 0;

        const uint64_t h = hash_tail(ring, n);
        hashes.push_back(h);
        const int c = ++counts[h];
        if (hashes.size() > max_win) {
            const uint64_t old_h = hashes.front();
            hashes.pop_front();
            auto it = counts.find(old_h);
            if (it != counts.end()) {
                if (--it->second <= 0) counts.erase(it);
            }
        }
        return c;
    }

    static std::string normalize_clause(const std::string& raw) {
        std::string out;
        out.reserve(raw.size());
        bool prev_sp = true;
        for (unsigned char c : raw) {
            if (c < 128) {
                if (std::isspace(c)) {
                    if (!prev_sp) { out.push_back(' '); prev_sp = true; }
                } else {
                    out.push_back(static_cast<char>(std::tolower(c)));
                    prev_sp = false;
                }
            } else {
                out.push_back(static_cast<char>(c));
                prev_sp = false;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }

    bool commit_clause() {
        const std::string norm = normalize_clause(cur_clause_);
        cur_clause_.clear();
        if (norm.size() < kClauseMinLen) return false;
        const int c = ++clause_counts_[norm];
        clause_ring_.push_back(norm);
        if (clause_ring_.size() > kClauseWindow) {
            const std::string& old = clause_ring_.front();
            auto it = clause_counts_.find(old);
            if (it != clause_counts_.end()) {
                if (--it->second <= 0) clause_counts_.erase(it);
            }
            clause_ring_.pop_front();
        }
        return c >= kClauseLimit;
    }

    bool observe_clauses(const std::string& piece) {
        for (char ch : piece) {
            if (ch == '\n' || ch == '.' || ch == '?' || ch == '!') {
                if (commit_clause()) return true;
            } else {
                if (cur_clause_.size() < 512) cur_clause_.push_back(ch);
            }
        }
        return false;
    }

    bool observe_hesitation(const std::string& piece) {
        if (piece.empty()) return false;
        for (unsigned char c : piece) {
            tail_text_.push_back(c < 128 ? static_cast<char>(std::tolower(c)) : static_cast<char>(c));
        }
        if (tail_text_.size() > 96) {
            tail_text_.erase(0, tail_text_.size() - 64);
        }
        static const char* kPivots[] = {
            "wait,", "wait.", "wait ", "actually,", "hold on,", "hold on.",
            "let me double-check", "let me double check", "let me re-check",
            "let me recheck", "let me check again", "khoan đã", "kiểm tra lại"
        };
        bool hit = false;
        for (const char* p : kPivots) {
            const size_t plen = std::char_traits<char>::length(p);
            if (tail_text_.size() >= plen &&
                tail_text_.compare(tail_text_.size() - plen, plen, p) == 0) {
                hit = true;
                break;
            }
        }
        if (hit) {
            if (hesitation_positions_.empty() || think_toks_ - hesitation_positions_.back() >= 4) {
                hesitation_positions_.push_back(think_toks_);
            }
        }
        while (!hesitation_positions_.empty() && think_toks_ - hesitation_positions_.front() > kHesitationWindow) {
            hesitation_positions_.pop_front();
        }
        return think_toks_ >= kHesitationMinThinkToks &&
               static_cast<int>(hesitation_positions_.size()) >= kHesitationLimit;
    }

    void update_dsml_state(const std::string& piece) {
        if (piece.find("Chorus") != std::string::npos || piece.find("CHORUS") != std::string::npos ||
            piece.find("khúc") != std::string::npos || piece.find("KHÚC") != std::string::npos) {
            in_song_chorus_ = true;
        }
        if (piece.empty()) return;
        post_tail_text_.append(piece);
        if (post_tail_text_.size() > 160) {
            post_tail_text_.erase(0, post_tail_text_.size() - 96);
        }
        static const char* kOpen1 = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>";
        static const char* kOpen2 = "<\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke";
        static const char* kClose1 = "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "function_calls>";
        static const char* kClose2 = "</\xef\xbd\x9c" "DSML\xef\xbd\x9c" "invoke>";
        const size_t open_pos = std::max(
            post_tail_text_.rfind(kOpen1) == std::string::npos ? 0 : post_tail_text_.rfind(kOpen1) + 1,
            post_tail_text_.rfind(kOpen2) == std::string::npos ? 0 : post_tail_text_.rfind(kOpen2) + 1
        );
        const size_t close_pos = std::max(
            post_tail_text_.rfind(kClose1) == std::string::npos ? 0 : post_tail_text_.rfind(kClose1) + 1,
            post_tail_text_.rfind(kClose2) == std::string::npos ? 0 : post_tail_text_.rfind(kClose2) + 1
        );
        if (open_pos > close_pos) {
            in_dsml_call_ = true;
        } else if (close_pos > open_pos) {
            in_dsml_call_ = false;
        }
    }

    bool has_contiguous_period_loop(int min_reps, size_t min_span) const {
        const size_t n = post_ring_.size();
        const size_t max_p = std::min(kPostMaxPeriod, n / static_cast<size_t>(min_reps));
        for (size_t p = 1; p <= max_p; ++p) {
            // Fast O(1) rejection on the latest token
            if (post_ring_[n - 1] != post_ring_[n - 1 - p]) continue;
            const size_t need_reps = std::max(static_cast<size_t>(min_reps), (min_span + p - 1) / p);
            const size_t need_toks = need_reps * p;
            if (need_toks > n) continue;
            bool ok = true;
            const size_t checks = need_toks - p;
            for (size_t i = 1; i <= checks; ++i) {
                if (post_ring_[n - i] != post_ring_[n - i - p]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
        return false;
    }
};

} // namespace dsv41
} // namespace hf
