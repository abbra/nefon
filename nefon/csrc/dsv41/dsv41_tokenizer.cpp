#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "dsv41_tokenizer.hpp"
#include "dsv41_unicode_fold.hpp"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {
namespace dsv41 {
namespace {

uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

void build_byte_level_tables(std::string byte_to_utf8[256], std::unordered_map<std::string, uint8_t>& utf8_to_byte) {
    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    };
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        int cp = direct[b] ? b : next_cp++;
        byte_to_utf8[b] = cp_to_utf8(cp);
        utf8_to_byte[byte_to_utf8[b]] = static_cast<uint8_t>(b);
    }
}

std::string decode_byte_level_piece(const std::string& raw, const std::unordered_map<std::string, uint8_t>& utf8_to_byte) {
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        uint8_t c = static_cast<uint8_t>(raw[i]);
        size_t clen = 1;
        if ((c & 0xE0) == 0xC0) clen = 2;
        else if ((c & 0xF0) == 0xE0) clen = 3;
        else if ((c & 0xF8) == 0xF0) clen = 4;
        if (i + clen > raw.size()) clen = 1;
        std::string ch = raw.substr(i, clen);
        auto it = utf8_to_byte.find(ch);
        if (it != utf8_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(ch);
        }
        i += clen;
    }
    return out;
}

bool has_utf8_replacement_char(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            ++i;
        } else if ((b0 & 0xE0) == 0xC0) {
            if (i + 1 >= n) return true;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0) != 0x80 || b0 < 0xC2) return true;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            if (i + 2 >= n) return true;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return true;
            uint32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF) || cp == 0xFFFD) return true;
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0) {
            if (i + 3 >= n) return true;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return true;
            uint32_t cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) return true;
            i += 4;
        } else {
            return true;
        }
    }
    return false;
}

std::string normalize_for_engram(const std::string& s) {
    std::string folded;
    folded.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            char c = static_cast<char>(b0);
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            folded.push_back(c);
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t clen = 1;
        if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3F);
            clen = 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((b0 & 0x0F) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3F);
            clen = 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((b0 & 0x07) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3F) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3F);
            clen = 4;
        }
        const UnicodeFoldEntry* lo = kDsv41UnicodeFold;
        const UnicodeFoldEntry* hi = kDsv41UnicodeFold + kDsv41UnicodeFoldCount;
        const UnicodeFoldEntry* it = std::lower_bound(lo, hi, cp, [](const UnicodeFoldEntry& e, uint32_t key) {
            return e.cp < key;
        });
        if (it != hi && it->cp == cp) {
            folded.append(it->folded);
        } else {
            folded.append(s, i, clen);
        }
        i += clen;
    }

    std::string collapsed;
    collapsed.reserve(folded.size());
    bool prev_ws = false;
    for (char c : folded) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!prev_ws) {
                collapsed.push_back(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push_back(c);
            prev_ws = false;
        }
    }
    if (collapsed == " ") return " ";
    size_t st = 0;
    while (st < collapsed.size() && std::isspace(static_cast<unsigned char>(collapsed[st]))) ++st;
    size_t en = collapsed.size();
    while (en > st && std::isspace(static_cast<unsigned char>(collapsed[en - 1]))) --en;
    return collapsed.substr(st, en - st);
}

void split_isolated_pcre2(pcre2_code* re, const std::string& in, std::vector<std::string>& out) {
    if (!re || in.empty()) {
        if (!in.empty()) out.push_back(in);
        return;
    }
    pcre2_match_data* mdata = pcre2_match_data_create_from_pattern(re, nullptr);
    PCRE2_SIZE pos = 0;
    const PCRE2_SIZE len = in.size();
    uint32_t match_opts = 0;
    while (pos < len) {
        int rc = pcre2_jit_match(re, reinterpret_cast<PCRE2_SPTR>(in.data()), len, pos, match_opts, mdata, nullptr);
        if (rc == PCRE2_ERROR_JIT_BADOPTION || rc == PCRE2_ERROR_BADMAGIC) {
            rc = pcre2_match(re, reinterpret_cast<PCRE2_SPTR>(in.data()), len, pos, match_opts, mdata, nullptr);
        }
        if (rc >= 0) match_opts = PCRE2_NO_UTF_CHECK;
        if (rc < 0) {
            out.push_back(in.substr(pos));
            break;
        }
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(mdata);
        if (ov[0] > pos) {
            out.push_back(in.substr(pos, ov[0] - pos));
        }
        if (ov[1] > ov[0]) {
            out.push_back(in.substr(ov[0], ov[1] - ov[0]));
            pos = ov[1];
        } else {
            out.push_back(in.substr(pos, 1));
            ++pos;
        }
    }
    pcre2_match_data_free(mdata);
}

} // namespace

Dsv41Tokenizer::~Dsv41Tokenizer() {
    for (auto* re : split_regexes_) {
        if (re) pcre2_code_free(re);
    }
    split_regexes_.clear();
}

void Dsv41Tokenizer::load(const std::string& model_dir, const Dsv41Config& cfg) {
    for (auto* re : split_regexes_) {
        if (re) pcre2_code_free(re);
    }
    split_regexes_.clear();

    bos_id_ = cfg.bos_token_id;
    eos_id_ = cfg.eos_token_id;
    pad_id_ = cfg.pad_token_id;
    engram_lay_ = Dsv41EngramLayout::build(cfg);

    const std::string tj_path = model_dir + "/tokenizer.json";
    std::ifstream f(tj_path);
    if (!f.is_open()) {
        throw std::runtime_error("Dsv41Tokenizer: failed to open " + tj_path);
    }
    nlohmann::json root;
    f >> root;

    if (root.contains("pre_tokenizer") && root["pre_tokenizer"].is_object()) {
        const auto& pt = root["pre_tokenizer"];
        auto compile_split = [&](const nlohmann::json& sub) {
            if (sub.value("type", "") == "Split" && sub.contains("pattern") &&
                sub["pattern"].is_object() && sub["pattern"].contains("Regex")) {
                const std::string pat = sub["pattern"]["Regex"].get<std::string>();
                int errcode = 0;
                PCRE2_SIZE erroff = 0;
                pcre2_code* re = pcre2_compile(
                    reinterpret_cast<PCRE2_SPTR>(pat.data()), pat.size(),
                    PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
                if (!re) {
                    throw std::runtime_error("Dsv41Tokenizer: PCRE2 compile failed for pattern: " + pat);
                }
                pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
                split_regexes_.push_back(re);
            }
        };
        if (pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
            for (const auto& sub : pt["pretokenizers"]) compile_split(sub);
        } else {
            compile_split(pt);
        }
    }

    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    build_byte_level_tables(byte_to_utf8, utf8_to_byte);

    int32_t max_id = 0;
    if (root.contains("model") && root["model"].contains("vocab")) {
        for (auto it = root["model"]["vocab"].begin(); it != root["model"]["vocab"].end(); ++it) {
            max_id = std::max(max_id, it.value().get<int32_t>());
        }
    }
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            max_id = std::max(max_id, at.value("id", 0));
        }
    }

    id_to_piece_.assign(static_cast<size_t>(max_id + 1), "");
    id_to_raw_token_.assign(static_cast<size_t>(max_id + 1), "");
    is_special_.assign(static_cast<size_t>(max_id + 1), 0u);
    is_added_.assign(static_cast<size_t>(max_id + 1), 0u);
    added_to_id_.clear();
    piece_to_id_.clear();
    merge_ranks_.clear();
    specials_.clear();

    if (root.contains("model") && root["model"].contains("vocab")) {
        for (auto it = root["model"]["vocab"].begin(); it != root["model"]["vocab"].end(); ++it) {
            const std::string& raw = it.key();
            int32_t id = it.value().get<int32_t>();
            if (id >= 0 && id <= max_id) {
                id_to_raw_token_[id] = raw;
                id_to_piece_[id] = decode_byte_level_piece(raw, utf8_to_byte);
                piece_to_id_[id_to_piece_[id]] = id;
            }
        }
    }

    if (root.contains("model") && root["model"].contains("merges") && root["model"]["merges"].is_array()) {
        int32_t rank = 0;
        for (const auto& m : root["model"]["merges"]) {
            std::string a, b;
            if (m.is_string()) {
                const std::string s = m.get<std::string>();
                size_t sp = s.find(' ');
                if (sp == std::string::npos) { ++rank; continue; }
                a = s.substr(0, sp);
                b = s.substr(sp + 1);
            } else if (m.is_array() && m.size() == 2) {
                a = m[0].get<std::string>();
                b = m[1].get<std::string>();
            } else {
                ++rank;
                continue;
            }
            a = decode_byte_level_piece(a, utf8_to_byte);
            b = decode_byte_level_piece(b, utf8_to_byte);
            auto ita = piece_to_id_.find(a);
            auto itb = piece_to_id_.find(b);
            if (ita != piece_to_id_.end() && itb != piece_to_id_.end()) {
                merge_ranks_[pack_pair(ita->second, itb->second)] = rank;
            }
            ++rank;
        }
    }

    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const auto& at : root["added_tokens"]) {
            const std::string content = at.value("content", "");
            int32_t id = at.value("id", -1);
            if (!content.empty() && id >= 0 && id <= max_id) {
                id_to_raw_token_[id] = content;
                id_to_piece_[id] = content;
                piece_to_id_[content] = id;
                is_special_[id] = at.value("special", true) ? 1u : 0u;
                is_added_[id] = 1u;
                added_to_id_[content] = id;
                specials_.push_back({content, id});
            }
        }
        std::sort(specials_.begin(), specials_.end(), [](const SpecialEntry& a, const SpecialEntry& b) {
            return a.text.size() > b.text.size();
        });
    }

    auto find_added = [&](const char* tok, int32_t fallback) {
        auto it = added_to_id_.find(tok);
        return (it != added_to_id_.end()) ? it->second : fallback;
    };
    image_id_       = find_added("<｜deepseek_image｜>", cfg.image_token_id);
    dsml_id_        = find_added("｜DSML｜", 128825);
    think_start_id_ = find_added("<think>", 128821);
    think_end_id_   = find_added("</think>", 128822);
    build_compressed_token_map(cfg.engram_pad_token_id);
}

void Dsv41Tokenizer::build_compressed_token_map(int32_t engram_pad_token_id) {
    const int N = static_cast<int>(id_to_piece_.size());
    compressed_map_.assign(static_cast<size_t>(N), 0);
    std::unordered_map<std::string, int32_t> key_to_new;
    key_to_new.reserve(static_cast<size_t>(N));

    for (int tid = 0; tid < N; ++tid) {
        const std::string& decoded = id_to_piece_[tid];
        std::string key;
        if (has_utf8_replacement_char(decoded)) {
            key = id_to_raw_token_[tid];
        } else {
            std::string normalized = normalize_for_engram(decoded);
            key = normalized.empty() ? decoded : normalized;
        }
        auto it = key_to_new.find(key);
        int32_t nid = 0;
        if (it == key_to_new.end()) {
            nid = static_cast<int32_t>(key_to_new.size());
            key_to_new.emplace(std::move(key), nid);
        } else {
            nid = it->second;
        }
        compressed_map_[tid] = nid;
    }
    compressed_vocab_size_ = static_cast<int>(key_to_new.size());
    engram_pad_mapped_ = (engram_pad_token_id >= 0 && engram_pad_token_id < N)
        ? compressed_map_[engram_pad_token_id]
        : 0;
}

void Dsv41Tokenizer::bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    auto full_it = piece_to_id_.find(piece);
    if (full_it != piece_to_id_.end() && !is_special_[full_it->second] && !is_added_[full_it->second]) {
        out.push_back(full_it->second);
        return;
    }
    std::vector<int32_t> syms;
    syms.reserve(piece.size());
    for (unsigned char c : piece) {
        std::string s(1, static_cast<char>(c));
        auto it = piece_to_id_.find(s);
        if (it != piece_to_id_.end()) {
            syms.push_back(it->second);
        }
    }
    if (syms.size() <= 1) {
        out.insert(out.end(), syms.begin(), syms.end());
        return;
    }
    while (syms.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_pos = syms.size();
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merge_ranks_.find(pack_pair(syms[i], syms[i + 1]));
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_pos == syms.size()) break;
        const std::string merged = id_to_piece_[syms[best_pos]] + id_to_piece_[syms[best_pos + 1]];
        auto mit = piece_to_id_.find(merged);
        if (mit == piece_to_id_.end()) break;
        syms[best_pos] = mit->second;
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
    }
    out.insert(out.end(), syms.begin(), syms.end());
}

void Dsv41Tokenizer::encode_ordinary(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    std::vector<std::string> cur{text}, next;
    for (pcre2_code* re : split_regexes_) {
        next.clear();
        for (const auto& chunk : cur) {
            split_isolated_pcre2(re, chunk, next);
        }
        cur.swap(next);
    }
    for (const auto& piece : cur) {
        bpe_encode_piece(piece, out);
    }
}

std::vector<int32_t> Dsv41Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 4);
    if (add_bos) out.push_back(bos_id_);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        const SpecialEntry* best_sp = nullptr;
        for (const auto& sp : specials_) {
            size_t found = text.find(sp.text, pos);
            if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
                best_pos = found;
                best_sp = &sp;
            }
        }
        if (!best_sp) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_sp->id);
        pos = best_pos + best_sp->text.size();
    }
    return out;
}

std::string Dsv41Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) return "";
    return id_to_piece_[id];
}

std::string Dsv41Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) continue;
        if (skip_special_tokens && is_special_[id]) continue;
        out.append(id_to_piece_[id]);
    }
    return out;
}

namespace {

using ojson = nlohmann::ordered_json;

static constexpr const char* kBosTok = "<｜begin▁of▁sentence｜>";
static constexpr const char* kEosTok = "<｜end▁of▁sentence｜>";
static constexpr const char* kSysTok = "<｜System｜>";
static constexpr const char* kUserTok = "<｜User｜>";
static constexpr const char* kAsstTok = "<｜Assistant｜>";
static constexpr const char* kThinkStart = "<think>";
static constexpr const char* kThinkEnd = "</think>";
static constexpr const char* kDsmlTok = "｜DSML｜";
static constexpr const char* kReminderTok = "<｜latest_reminder｜>";
static constexpr const char* kImgTok = "<｜deepseek_image｜>";

static constexpr const char* kGroundingToks[] = {
    "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
    "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>",
};

struct PromptBuilder {
    std::string text;
    std::vector<std::pair<size_t, size_t>> spans;

    void append_lit(const std::string& s) { text.append(s); }
    void append_lit(const char* s) { text.append(s); }
    void append_sp(const std::string& s) {
        if (s.empty()) return;
        const size_t st = text.size();
        text.append(s);
        spans.emplace_back(st, text.size());
    }
    void append_asst(const std::string& s) {
        if (s.empty()) return;
        const size_t base = text.size();
        text.append(s);
        std::vector<std::pair<size_t, size_t>> found;
        for (const char* gt : kGroundingToks) {
            const size_t gl = std::strlen(gt);
            size_t pos = 0;
            while ((pos = s.find(gt, pos)) != std::string::npos) {
                found.emplace_back(base + pos, base + pos + gl);
                pos += gl;
            }
        }
        std::sort(found.begin(), found.end());
        size_t last_end = base;
        for (const auto& sp : found) {
            if (sp.first >= last_end) {
                spans.push_back(sp);
                last_end = sp.second;
            }
        }
    }
};

static std::string py_json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

static void dump_py_ojson(const ojson& v, std::string& out) {
    if (v.is_null()) { out += "null"; return; }
    if (v.is_boolean()) { out += v.get<bool>() ? "true" : "false"; return; }
    if (v.is_number_integer()) { out += std::to_string(v.get<int64_t>()); return; }
    if (v.is_number_unsigned()) { out += std::to_string(v.get<uint64_t>()); return; }
    if (v.is_number_float()) { out += v.dump(); return; }
    if (v.is_string()) { out += py_json_escape_str(v.get<std::string>()); return; }
    if (v.is_array()) {
        out.push_back('[');
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) out += ", ";
            dump_py_ojson(v[i], out);
        }
        out.push_back(']');
        return;
    }
    if (v.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += py_json_escape_str(it.key());
            out += ": ";
            dump_py_ojson(it.value(), out);
        }
        out.push_back('}');
    }
}

static std::string to_py_ojson_str(const ojson& v) {
    std::string out;
    dump_py_ojson(v, out);
    return out;
}

static std::pair<std::string, std::string> split_tool_name(const std::string& name, const std::string& ns_in) {
    const size_t sep = name.find("::");
    std::string ns = ns_in;
    std::string bare = name;
    if (sep != std::string::npos) {
        const std::string prefix = name.substr(0, sep);
        if (!ns.empty() && ns != prefix) {
            throw std::invalid_argument("Conflicting tool namespaces: " + ns + " != " + prefix);
        }
        ns = prefix;
        bare = name.substr(sep + 2);
    }
    return {ns, bare};
}

static std::string qualify_tool_name(const std::string& name, const std::string& ns_in) {
    auto [ns, bare] = split_tool_name(name, ns_in);
    return ns.empty() ? bare : (ns + "::" + bare);
}

static void render_tools_block(PromptBuilder& pb, const ojson& tools_arr) {
    pb.append_lit("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" calls>\" block like the following:\n\n<");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" calls>\n<");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" invoke name=\"$TOOL_NAME\">\n<");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" parameter>\n...\n</");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" invoke>\n<");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" invoke name=\"$TOOL_NAME2\">\n...\n</");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" invoke>\n</");
    pb.append_sp(kDsmlTok);
    pb.append_lit(" calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    pb.append_sp(kThinkStart);
    pb.append_lit("), you MUST output your complete reasoning inside ");
    pb.append_sp(kThinkStart);
    pb.append_lit("...");
    pb.append_sp(kThinkEnd);
    pb.append_lit(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    pb.append_sp(kThinkEnd);
    pb.append_lit(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");

    for (size_t i = 0; i < tools_arr.size(); ++i) {
        if (i) pb.append_lit("\n");
        const ojson& tool = tools_arr[i];
        ojson fn = tool.contains("function") ? tool["function"] : tool;
        std::string ns_name, ns_desc;
        if (tool.contains("namespace") && !tool["namespace"].is_null()) {
            if (tool["namespace"].is_string()) ns_name = tool["namespace"].get<std::string>();
            else if (tool["namespace"].is_object()) {
                ns_name = tool["namespace"].value("name", "");
                ns_desc = tool["namespace"].value("description", "");
            }
        } else if (fn.contains("namespace") && !fn["namespace"].is_null()) {
            if (fn["namespace"].is_string()) ns_name = fn["namespace"].get<std::string>();
            else if (fn["namespace"].is_object()) {
                ns_name = fn["namespace"].value("name", "");
                ns_desc = fn["namespace"].value("description", "");
            }
        }
        fn.erase("namespace");
        if (fn.contains("name") && fn["name"].is_string()) {
            fn["name"] = qualify_tool_name(fn["name"].get<std::string>(), ns_name);
        }
        if (!ns_desc.empty()) {
            std::string cur_d = (fn.contains("description") && fn["description"].is_string()) ? fn["description"].get<std::string>() : "";
            fn["description"] = ns_desc + "\n" + cur_d;
        }
        pb.append_lit(to_py_ojson_str(fn));
    }
    pb.append_lit("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

static void render_dsml_args(PromptBuilder& pb, const std::string& args_json) {
    ojson parsed;
    bool is_obj = false;
    try {
        ojson cur = ojson::parse(args_json);
        for (int i = 0; i < 2 && cur.is_string(); ++i) {
            try { cur = ojson::parse(cur.get<std::string>()); } catch (...) { break; }
        }
        if (cur.is_object()) { parsed = std::move(cur); is_obj = true; }
    } catch (...) {}
    if (!is_obj) {
        parsed = ojson::object();
        parsed["arguments"] = args_json;
    }
    bool first = true;
    for (auto it = parsed.begin(); it != parsed.end(); ++it) {
        if (!first) pb.append_lit("\n");
        first = false;
        const bool is_str = it.value().is_string();
        pb.append_lit("<");
        pb.append_sp(kDsmlTok);
        pb.append_lit(" parameter name=\"");
        pb.append_asst(it.key());
        pb.append_lit(is_str ? "\" string=\"true\">" : "\" string=\"false\">");
        pb.append_asst(is_str ? it.value().get<std::string>() : to_py_ojson_str(it.value()));
        pb.append_lit("</");
        pb.append_sp(kDsmlTok);
        pb.append_lit(" parameter>");
    }
}

static std::string task_sp_token(const std::string& task) {
    if (task == "action") return "<｜action｜>";
    if (task == "query") return "<｜query｜>";
    if (task == "authority") return "<｜authority｜>";
    if (task == "domain") return "<｜domain｜>";
    if (task == "title") return "<｜title｜>";
    if (task == "read_url") return "<｜read_url｜>";
    throw std::invalid_argument("Invalid task: '" + task + "'");
}

static void validate_no_img_token(const Dsv41ChatMessage& m) {
    if (m.content.find(kImgTok) != std::string::npos) {
        throw std::invalid_argument("Message content contains image special token '<｜deepseek_image｜>'");
    }
    if (m.reasoning_content.find(kImgTok) != std::string::npos) {
        throw std::invalid_argument("reasoning_content contains image special token '<｜deepseek_image｜>'");
    }
    std::function<void(const std::vector<Dsv41ContentBlock>&)> chk = [&](const std::vector<Dsv41ContentBlock>& blks) {
        for (const auto& b : blks) {
            if (b.type == "text" && b.text.find(kImgTok) != std::string::npos) {
                throw std::invalid_argument("Text block contains image placeholder '<｜deepseek_image｜>'");
            }
            if (b.type == "tool_result") {
                if (!b.nested.empty()) chk(b.nested);
                else if (b.text.find(kImgTok) != std::string::npos) {
                    throw std::invalid_argument("tool_result contains image placeholder '<｜deepseek_image｜>'");
                }
            }
        }
    };
    if (m.has_content_blocks) chk(m.content_blocks);
}

static int find_last_user_index(const std::vector<Dsv41ChatMessage>& msgs) {
    for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
        const auto& m = msgs[i];
        if (m.role == "user" || (m.role == "system" && i > 0)) {
            if (m.has_content_blocks && !m.content_blocks.empty()) {
                bool has_user_blk = false;
                for (const auto& b : m.content_blocks) {
                    if (b.type == "text" || b.type == "image" || b.type == "image_url") { has_user_blk = true; break; }
                }
                if (!has_user_blk) continue;
            }
            return i;
        }
    }
    return -1;
}

static Dsv41ContentBlock parse_block_ojson(const ojson& b) {
    Dsv41ContentBlock cb;
    if (!b.is_object()) return cb;
    cb.type = b.value("type", "text");
    if (cb.type == "text") {
        cb.text = b.value("text", "");
    } else if (cb.type == "image_url") {
        if (b.contains("image_url")) {
            if (b["image_url"].is_string()) cb.image_source = b["image_url"].get<std::string>();
            else if (b["image_url"].is_object()) cb.image_source = b["image_url"].value("url", "");
        }
    } else if (cb.type == "image") {
        if (b.contains("url") && b["url"].is_string()) cb.image_source = b["url"].get<std::string>();
        else if (b.contains("source") && b["source"].is_object()) {
            const auto& src = b["source"];
            if (src.value("type", "") == "base64") {
                cb.image_source = "data:" + src.value("media_type", "image/png") + ";base64," + src.value("data", "");
            } else {
                cb.image_source = src.value("url", "");
            }
        } else if (b.contains("data") && b["data"].is_string()) {
            cb.image_source = b["data"].get<std::string>();
        }
    } else if (cb.type == "tool_result") {
        cb.tool_use_id = b.value("tool_use_id", "");
        if (b.contains("content")) {
            if (b["content"].is_string()) cb.text = b["content"].get<std::string>();
            else if (b["content"].is_array()) {
                for (const auto& nb : b["content"]) cb.nested.push_back(parse_block_ojson(nb));
            }
        }
    }
    return cb;
}

static Dsv41ChatMessage parse_msg_ojson(const ojson& m) {
    Dsv41ChatMessage cm;
    cm.role = (m.contains("role") && m["role"].is_string()) ? m["role"].get<std::string>() : "user";
    if (cm.role == "developer") cm.role = "system";
    if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) cm.reasoning_content = m["reasoning_content"].get<std::string>();
    if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) cm.tool_call_id = m["tool_call_id"].get<std::string>();
    if (m.contains("name") && m["name"].is_string()) cm.name = m["name"].get<std::string>();
    if (m.contains("task") && m["task"].is_string()) cm.task = m["task"].get<std::string>();
    if (m.contains("wo_eos") && m["wo_eos"].is_boolean()) cm.wo_eos = m["wo_eos"].get<bool>();
    if (m.contains("tools") && m["tools"].is_array() && !m["tools"].empty()) cm.tools_json = m["tools"].dump();
    if (m.contains("response_format") && !m["response_format"].is_null()) cm.response_format_json = m["response_format"].dump();
    if (m.contains("content_blocks") && m["content_blocks"].is_array()) {
        cm.has_content_blocks = true;
        for (const auto& b : m["content_blocks"]) cm.content_blocks.push_back(parse_block_ojson(b));
    } else if (m.contains("content")) {
        if (m["content"].is_string()) cm.content = m["content"].get<std::string>();
        else if (m["content"].is_array()) {
            cm.has_content_blocks = true;
            for (const auto& b : m["content"]) cm.content_blocks.push_back(parse_block_ojson(b));
        }
    }
    if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
        for (const auto& tc : m["tool_calls"]) {
            if (!tc.is_object()) continue;
            Dsv41ToolCall dtc;
            dtc.id = tc.value("id", "");
            const ojson& fn = tc.contains("function") ? tc["function"] : tc;
            if (dtc.id.empty() && fn.is_object()) dtc.id = fn.value("id", "");
            dtc.name = fn.value("name", "");
            if (tc.contains("namespace") && tc["namespace"].is_string()) dtc.namespace_name = tc["namespace"].get<std::string>();
            else if (fn.contains("namespace") && fn["namespace"].is_string()) dtc.namespace_name = fn["namespace"].get<std::string>();
            if (fn.contains("arguments")) {
                dtc.arguments_json = fn["arguments"].is_string() ? fn["arguments"].get<std::string>() : fn["arguments"].dump();
            } else {
                dtc.arguments_json = "{}";
            }
            cm.tool_calls.push_back(std::move(dtc));
        }
    }
    return cm;
}

} // namespace

int32_t Dsv41Tokenizer::added_token_id(const std::string& text) const {
    auto it = added_to_id_.find(text);
    return (it != added_to_id_.end()) ? it->second : -1;
}

std::vector<int32_t> Dsv41Tokenizer::encode_ordinary_text(const std::string& text) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 4);
    encode_ordinary(text, out);
    return out;
}

std::string Dsv41Tokenizer::to_py_json(const std::string& raw_json) {
    try {
        return to_py_ojson_str(ojson::parse(raw_json));
    } catch (...) {
        return raw_json;
    }
}

int Dsv41Tokenizer::parse_reasoning_effort(const std::string& s, bool* out_disable_thinking) {
    if (out_disable_thinking) *out_disable_thinking = false;
    std::string lo;
    lo.reserve(s.size());
    for (unsigned char c : s) lo.push_back(static_cast<char>(std::tolower(c)));
    if (lo == "none" || lo == "off" || lo == "0") {
        if (out_disable_thinking) *out_disable_thinking = true;
        return 0;
    }
    if (lo == "minimal") return 25;
    if (lo == "low") return 50;
    if (lo == "medium") return 60;
    if (lo == "high" || lo.empty()) return 75;
    if (lo == "xhigh") return 90;
    if (lo == "max") return 100;
    try {
        return std::clamp(std::stoi(lo), 1, 100);
    } catch (...) {
        return 75;
    }
}

Dsv41EncodedPrompt Dsv41Tokenizer::encode_chat(
    const std::vector<Dsv41ChatMessage>& input_messages,
    const Dsv41ChatOptions& opts
) const {
    const std::string mode = (opts.thinking_mode == "chat") ? "chat" : "thinking";
    const int effort = (opts.reasoning_effort <= 0) ? 75 : std::clamp(opts.reasoning_effort, 1, 100);

    std::vector<Dsv41ChatMessage> msgs = input_messages;
    for (auto& m : msgs) {
        if (m.role == "developer") m.role = "system";
    }
    if (!opts.tools_json.empty() && !msgs.empty() && msgs[0].tools_json.empty()) {
        msgs[0].tools_json = opts.tools_json;
    }
    if (!opts.response_format_json.empty() && !msgs.empty() && msgs[0].response_format_json.empty()) {
        msgs[0].response_format_json = opts.response_format_json;
    }
    for (const auto& m : msgs) validate_no_img_token(m);

    std::vector<Dsv41ChatMessage> merged;
    merged.reserve(msgs.size());
    for (auto m : msgs) {
        if (m.role == "tool") {
            Dsv41ContentBlock tb;
            tb.type = "tool_result";
            tb.tool_use_id = m.tool_call_id;
            if (m.has_content_blocks && m.content.empty()) tb.nested = std::move(m.content_blocks);
            else tb.text = m.content;
            if (!merged.empty() && merged.back().role == "user" && merged.back().has_content_blocks) {
                merged.back().content_blocks.push_back(std::move(tb));
            } else {
                Dsv41ChatMessage um;
                um.role = "user";
                um.has_content_blocks = true;
                um.content_blocks.push_back(std::move(tb));
                merged.push_back(std::move(um));
            }
        } else if (m.role == "user") {
            if (!m.has_content_blocks) {
                Dsv41ContentBlock tb;
                tb.type = "text";
                tb.text = m.content;
                m.content_blocks.push_back(std::move(tb));
                m.has_content_blocks = true;
            }
            if (!merged.empty() && merged.back().role == "user" && merged.back().has_content_blocks && merged.back().task.empty()) {
                for (auto& b : m.content_blocks) merged.back().content_blocks.push_back(std::move(b));
            } else {
                merged.push_back(std::move(m));
            }
        } else {
            merged.push_back(std::move(m));
        }
    }

    std::unordered_map<std::string, int> last_call_order;
    for (auto& m : merged) {
        if (m.role == "assistant" && !m.tool_calls.empty()) {
            last_call_order.clear();
            for (int i = 0; i < static_cast<int>(m.tool_calls.size()); ++i) {
                if (!m.tool_calls[i].id.empty()) last_call_order[m.tool_calls[i].id] = i;
            }
        } else if (m.role == "user" && m.has_content_blocks && !last_call_order.empty()) {
            std::vector<Dsv41ContentBlock> tblocks;
            for (const auto& b : m.content_blocks) if (b.type == "tool_result") tblocks.push_back(b);
            if (tblocks.size() > 1) {
                std::stable_sort(tblocks.begin(), tblocks.end(), [&](const Dsv41ContentBlock& a, const Dsv41ContentBlock& b) {
                    auto ia = last_call_order.find(a.tool_use_id);
                    auto ib = last_call_order.find(b.tool_use_id);
                    int ka = (ia != last_call_order.end()) ? ia->second : 0;
                    int kb = (ib != last_call_order.end()) ? ib->second : 0;
                    return ka < kb;
                });
                size_t si = 0;
                for (auto& b : m.content_blocks) if (b.type == "tool_result") b = std::move(tblocks[si++]);
            }
        }
    }

    Dsv41EncodedPrompt res;
    std::function<void(std::vector<Dsv41ContentBlock>&)> collect_imgs = [&](std::vector<Dsv41ContentBlock>& blks) {
        for (auto& b : blks) {
            if (b.type == "image" || b.type == "image_url") {
                if (b.image_source.empty()) throw std::invalid_argument("Image block does not contain a valid source");
                res.image_sources.push_back(b.image_source);
            } else if (b.type == "tool_result" && !b.nested.empty()) {
                collect_imgs(b.nested);
            }
        }
    };
    for (auto& m : merged) if (m.has_content_blocks) collect_imgs(m.content_blocks);

    bool eff_drop = opts.drop_thinking;
    for (const auto& m : merged) if (!m.tools_json.empty()) { eff_drop = false; break; }

    int last_user_idx = find_last_user_index(merged);
    if (mode == "thinking" && eff_drop) {
        std::vector<Dsv41ChatMessage> kept;
        kept.reserve(merged.size());
        for (int i = 0; i < static_cast<int>(merged.size()); ++i) {
            auto& m = merged[i];
            if (m.role == "user" || m.role == "system" || m.role == "tool" || m.role == "latest_reminder" || i >= last_user_idx) {
                kept.push_back(std::move(m));
            } else if (m.role == "assistant") {
                m.reasoning_content.clear();
                kept.push_back(std::move(m));
            }
        }
        merged.swap(kept);
        last_user_idx = find_last_user_index(merged);
    }

    PromptBuilder pb;
    size_t first_user_span_idx = static_cast<size_t>(-1);
    if (opts.add_default_bos_token) pb.append_sp(kBosTok);

    const int n_msg = static_cast<int>(merged.size());
    for (int idx = 0; idx < n_msg; ++idx) {
        const auto& m = merged[idx];
        const bool has_re_prompt = (idx == 0 && mode == "thinking");
        if (idx == 0 && (has_re_prompt || m.role == "system")) pb.append_sp(kSysTok);
        if (has_re_prompt) {
            pb.append_lit("Reasoning Effort: " + std::to_string(effort) +
                          " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }

        if (m.role == "system") {
            if (idx > 0) pb.append_sp(kSysTok);
            if (m.has_content_blocks && m.content.empty()) {
                bool first = true;
                for (const auto& b : m.content_blocks) {
                    if (b.type == "text") {
                        if (!first) pb.append_lit("\n\n");
                        pb.append_lit(b.text);
                        first = false;
                    }
                }
            } else {
                pb.append_lit(m.content);
            }
            if (!m.tools_json.empty()) {
                ojson tarr = ojson::parse(m.tools_json);
                if (tarr.is_array() && !tarr.empty()) {
                    pb.append_lit("\n\n");
                    render_tools_block(pb, tarr);
                }
            }
            if (!m.response_format_json.empty()) {
                ojson rf = ojson::parse(m.response_format_json);
                pb.append_lit("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                pb.append_lit(to_py_ojson_str(rf));
            }
        } else if (m.role == "user") {
            if (first_user_span_idx == static_cast<size_t>(-1)) first_user_span_idx = pb.spans.size();
            pb.append_sp(kUserTok);
            auto render_blocks = [&](const std::vector<Dsv41ContentBlock>& blks, bool in_tool) {
                for (size_t bi = 0; bi < blks.size(); ++bi) {
                    if (bi) pb.append_lit("\n\n");
                    const auto& b = blks[bi];
                    if (b.type == "text") {
                        pb.append_lit(b.text);
                    } else if (b.type == "image" || b.type == "image_url") {
                        pb.append_sp(kImgTok);
                    } else if (!in_tool && b.type == "tool_result") {
                        pb.append_lit("<tool_result>");
                        if (!b.nested.empty()) {
                            for (size_t ni = 0; ni < b.nested.size(); ++ni) {
                                if (ni) pb.append_lit("\n\n");
                                const auto& nb = b.nested[ni];
                                if (nb.type == "text") pb.append_lit(nb.text);
                                else if (nb.type == "image" || nb.type == "image_url") pb.append_sp(kImgTok);
                                else pb.append_lit("[Unsupported " + nb.type + "]");
                            }
                        } else {
                            pb.append_lit(b.text);
                        }
                        pb.append_lit("</tool_result>");
                    } else {
                        pb.append_lit("[Unsupported " + b.type + "]");
                    }
                }
            };
            if (m.has_content_blocks) render_blocks(m.content_blocks, false);
            else pb.append_lit(m.content);
        } else if (m.role == "latest_reminder") {
            pb.append_sp(kReminderTok);
            pb.append_lit(m.content);
        } else if (m.role == "assistant") {
            const bool prev_has_task = (idx > 0 && !merged[idx - 1].task.empty());
            if (mode == "thinking" && !prev_has_task) {
                if (!eff_drop || idx > last_user_idx) {
                    pb.append_asst(m.reasoning_content);
                    pb.append_sp(kThinkEnd);
                }
            }
            pb.append_asst(m.content);
            if (!m.tool_calls.empty()) {
                pb.append_lit("\n\n<");
                pb.append_sp(kDsmlTok);
                pb.append_lit(" calls>\n");
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    if (ti) pb.append_lit("\n");
                    const auto& tc = m.tool_calls[ti];
                    pb.append_lit("<");
                    pb.append_sp(kDsmlTok);
                    pb.append_lit(" invoke name=\"" + qualify_tool_name(tc.name, tc.namespace_name) + "\">\n");
                    render_dsml_args(pb, tc.arguments_json);
                    pb.append_lit("\n</");
                    pb.append_sp(kDsmlTok);
                    pb.append_lit(" invoke>");
                }
                pb.append_lit("\n</");
                pb.append_sp(kDsmlTok);
                pb.append_lit(" calls>");
            }
            if (!m.wo_eos) pb.append_sp(kEosTok);
        } else {
            throw std::invalid_argument("Unknown role: " + m.role);
        }

        if (idx + 1 < n_msg && merged[idx + 1].role != "assistant" && merged[idx + 1].role != "latest_reminder") {
            continue;
        }
        if (idx + 1 == n_msg && !opts.add_generation_prompt) {
            continue;
        }
        if (!m.task.empty()) {
            const std::string tsp = task_sp_token(m.task);
            if (m.task != "action") {
                pb.append_sp(tsp);
            } else {
                pb.append_sp(kAsstTok);
                pb.append_sp(mode != "thinking" ? kThinkEnd : kThinkStart);
                pb.append_sp(tsp);
            }
        } else if (m.role == "user" || (m.role == "system" && idx > 0)) {
            pb.append_sp(kAsstTok);
            if (mode == "thinking" && (!eff_drop || idx >= last_user_idx)) {
                pb.append_sp(kThinkStart);
            } else {
                pb.append_sp(kThinkEnd);
            }
        }
    }

    res.text = std::move(pb.text);
    res.special_spans = std::move(pb.spans);
    res.token_ids.reserve(res.text.size() / 3 + 8);
    size_t cursor = 0;
    for (size_t si = 0; si < res.special_spans.size(); ++si) {
        const auto& [st, en] = res.special_spans[si];
        if (st > cursor) encode_ordinary(res.text.substr(cursor, st - cursor), res.token_ids);
        if (si == first_user_span_idx) res.system_prefix_tokens = static_cast<int>(res.token_ids.size());
        const std::string tok = res.text.substr(st, en - st);
        auto it = added_to_id_.find(tok);
        if (it == added_to_id_.end()) {
            throw std::runtime_error("Dsv41Tokenizer: missing control token in vocab: " + tok);
        }
        res.token_ids.push_back(it->second);
        cursor = en;
    }
    if (cursor < res.text.size()) encode_ordinary(res.text.substr(cursor), res.token_ids);
    return res;
}

Dsv41EncodedPrompt Dsv41Tokenizer::encode_chat_json(
    const std::string& json_str,
    const std::string& default_thinking_mode,
    bool add_generation_prompt
) const {
    ojson root = ojson::parse(json_str);
    Dsv41ChatOptions opts;
    opts.thinking_mode = default_thinking_mode;
    opts.add_generation_prompt = add_generation_prompt;
    const ojson* msgs_j = nullptr;
    if (root.is_array()) {
        msgs_j = &root;
    } else if (root.is_object()) {
        if (root.contains("thinking_mode") && root["thinking_mode"].is_string()) {
            opts.thinking_mode = root["thinking_mode"].get<std::string>();
        }
        if (root.contains("drop_thinking") && root["drop_thinking"].is_boolean()) {
            opts.drop_thinking = root["drop_thinking"].get<bool>();
        }
        if (root.contains("add_default_bos_token") && root["add_default_bos_token"].is_boolean()) {
            opts.add_default_bos_token = root["add_default_bos_token"].get<bool>();
        }
        if (root.contains("reasoning_effort") && !root["reasoning_effort"].is_null()) {
            if (root["reasoning_effort"].is_number_integer()) {
                opts.reasoning_effort = root["reasoning_effort"].get<int>();
            } else if (root["reasoning_effort"].is_string()) {
                bool dis = false;
                opts.reasoning_effort = parse_reasoning_effort(root["reasoning_effort"].get<std::string>(), &dis);
                if (dis) opts.thinking_mode = "chat";
            }
        }
        if (root.contains("tools") && root["tools"].is_array() && !root["tools"].empty()) {
            opts.tools_json = root["tools"].dump();
        }
        if (root.contains("response_format") && !root["response_format"].is_null()) {
            opts.response_format_json = root["response_format"].dump();
        }
        if (root.contains("messages") && root["messages"].is_array()) msgs_j = &root["messages"];
    }
    if (!msgs_j) throw std::invalid_argument("encode_chat_json: missing messages array");
    std::vector<Dsv41ChatMessage> msgs;
    msgs.reserve(msgs_j->size());
    for (const auto& m : *msgs_j) msgs.push_back(parse_msg_ojson(m));
    return encode_chat(msgs, opts);
}

std::string Dsv41Tokenizer::format_chat(
    const std::vector<Dsv41ChatMessage>& messages,
    bool add_generation_prompt,
    bool enable_thinking,
    const std::string& tools_json_lines,
    int reasoning_effort_pct
) const {
    Dsv41ChatOptions opts;
    opts.thinking_mode = enable_thinking ? "thinking" : "chat";
    opts.add_generation_prompt = add_generation_prompt;
    opts.reasoning_effort = reasoning_effort_pct;
    std::vector<Dsv41ChatMessage> msgs = messages;
    if (!tools_json_lines.empty()) {
        ojson tarr = ojson::array();
        size_t pos = 0;
        while (pos < tools_json_lines.size()) {
            size_t nl = tools_json_lines.find('\n', pos);
            std::string line = (nl == std::string::npos) ? tools_json_lines.substr(pos) : tools_json_lines.substr(pos, nl - pos);
            if (!line.empty()) {
                try {
                    ojson item = ojson::parse(line);
                    if (item.is_object() && !item.contains("function")) {
                        ojson wrap; wrap["type"] = "function"; wrap["function"] = std::move(item);
                        tarr.push_back(std::move(wrap));
                    } else {
                        tarr.push_back(std::move(item));
                    }
                } catch (...) {}
            }
            if (nl == std::string::npos) break;
            pos = nl + 1;
        }
        if (!tarr.empty()) {
            if (msgs.empty() || msgs[0].role != "system") {
                Dsv41ChatMessage sm; sm.role = "system"; sm.tools_json = tarr.dump();
                msgs.insert(msgs.begin(), std::move(sm));
            } else {
                msgs[0].tools_json = tarr.dump();
            }
        }
    }
    return encode_chat(msgs, opts).text;
}

void Dsv41Tokenizer::compute_engram_rows(
    const int32_t* all_tokens,
    int total_len,
    int eval_start,
    int eval_count,
    int64_t* out_rows
) const {
    const int L = static_cast<int>(engram_lay_.layer_ids.size());
    const int mx = engram_lay_.max_ngram;
    const int nh = engram_lay_.n_heads;
    const int cols = engram_lay_.cols;
    const int cm_sz = static_cast<int>(compressed_map_.size());

    auto map_tok = [&](int pos) -> int64_t {
        if (pos < 0 || pos >= total_len) return engram_pad_mapped_;
        int32_t tid = all_tokens[pos];
        if (tid < 0 || tid >= cm_sz) return engram_pad_mapped_;
        return compressed_map_[tid];
    };

    for (int t = 0; t < eval_count; ++t) {
        const int pos = eval_start + t;
        for (int li = 0; li < L; ++li) {
            const int64_t* mptr = engram_lay_.multipliers.data() + static_cast<size_t>(li) * mx;
            const int64_t* pptr = engram_lay_.flat_primes.data() + static_cast<size_t>(li) * cols;
            const int64_t* optr = engram_lay_.offsets.data() + static_cast<size_t>(li) * cols;

            int64_t c0 = map_tok(pos);
            uint64_t rolling = static_cast<uint64_t>(c0 * mptr[0]);
            int64_t* dst = out_rows + (static_cast<size_t>(t) * L + li) * cols;

            for (int ng = 1; ng < mx; ++ng) {
                int64_t cs = map_tok(pos - ng);
                rolling ^= static_cast<uint64_t>(cs * mptr[ng]);
                const int64_t r_signed = static_cast<int64_t>(rolling);
                for (int h = 0; h < nh; ++h) {
                    const int col = (ng - 1) * nh + h;
                    const int64_t pr = pptr[col];
                    int64_t rem = r_signed % pr;
                    if (rem < 0) rem += pr;
                    dst[col] = rem + optr[col];
                }
            }
        }
    }
}

} // namespace dsv41
} // namespace hf
