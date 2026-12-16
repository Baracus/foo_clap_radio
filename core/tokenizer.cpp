#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace clap {

namespace {
struct CpRange {
    uint32_t lo, hi;
};
#include "unicode_tables.inc"

template <size_t N>
bool in_table(const CpRange (&t)[N], uint32_t c) {
    auto it = std::upper_bound(std::begin(t), std::end(t), c, [](uint32_t v, const CpRange& r) { return v < r.lo; });
    return it != std::begin(t) && c <= (it - 1)->hi;
}
bool is_l(uint32_t c) { return in_table(kLetter, c); }
bool is_n(uint32_t c) { return in_table(kNumber, c); }
bool is_s(uint32_t c) { return in_table(kSpace, c); }
bool is_o(uint32_t c) { return !is_s(c) && !is_l(c) && !is_n(c); }

struct Cp {
    uint32_t c;
    size_t pos, len;  // byte span
};

std::vector<Cp> decode_utf8(std::string_view s) {
    std::vector<Cp> v;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char b = s[i];
        uint32_t c;
        size_t n;
        if (b < 0x80) { c = b; n = 1; }
        else if ((b >> 5) == 6) { c = b & 0x1F; n = 2; }
        else if ((b >> 4) == 14) { c = b & 0x0F; n = 3; }
        else if ((b >> 3) == 30) { c = b & 0x07; n = 4; }
        else { c = 0xFFFD; n = 1; }
        if (i + n > s.size()) { c = 0xFFFD; n = 1; }
        for (size_t k = 1; k < n; ++k) c = (c << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        v.push_back({c, i, n});
        i += n;
    }
    return v;
}
}  // namespace

std::vector<std::string> BpeTokenizer::pretokenize(std::string_view s) {
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    auto cps = decode_utf8(s);
    const size_t n = cps.size();
    std::vector<std::string> out;
    auto emit = [&](size_t a, size_t b) {  // code point range [a, b)
        out.emplace_back(s.substr(cps[a].pos, cps[b - 1].pos + cps[b - 1].len - cps[a].pos));
    };
    auto run = [&](size_t i, bool (*pred)(uint32_t)) {
        while (i < n && pred(cps[i].c)) ++i;
        return i;
    };
    size_t i = 0;
    while (i < n) {
        const uint32_t c = cps[i].c;
        if (c == '\'' && i + 1 < n) {
            const uint32_t d = cps[i + 1].c;
            if (d == 's' || d == 't' || d == 'm' || d == 'd') { emit(i, i + 2); i += 2; continue; }
            if (i + 2 < n) {
                const uint32_t e = cps[i + 2].c;
                if ((d == 'r' && e == 'e') || (d == 'v' && e == 'e') || (d == 'l' && e == 'l')) {
                    emit(i, i + 3); i += 3; continue;
                }
            }
        }
        const size_t j = (c == ' ' && i + 1 < n) ? i + 1 : i;  // optional leading space
        bool done = false;
        for (auto pred : {is_l, is_n, is_o}) {
            if (pred(cps[j].c)) {
                size_t e = run(j, pred);
                emit(i, e);
                i = e;
                done = true;
                break;
            }
        }
        if (done) continue;
        if (is_s(c)) {
            size_t e = run(i, is_s);
            if (e < n && e - i > 1) e -= 1;  // \s+(?!\S): leave the last space for the next token
            emit(i, e);
            i = e;
            continue;
        }
        emit(i, i + 1);  // unreachable in practice
        ++i;
    }
    return out;
}

BpeTokenizer::BpeTokenizer(const std::filesystem::path& vocab_json, const std::filesystem::path& merges_txt,
                           size_t model_max_length)
    : max_len_(model_max_length) {
    {
        std::ifstream f(vocab_json, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + vocab_json.string());
        auto j = nlohmann::json::parse(f);
        vocab_.reserve(j.size());
        for (auto& [k, v] : j.items()) vocab_.emplace(k, v.get<int64_t>());
    }
    {
        std::ifstream f(merges_txt, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + merges_txt.string());
        std::string line;
        int rank = 0;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.rfind("#version", 0) == 0) continue;
            ranks_.emplace(line, rank++);
        }
    }
    // GPT-2 bytes_to_unicode
    std::vector<int> bs, cs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    cs = bs;
    int extra = 0;
    for (int b = 0; b < 256; ++b)
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + extra++);
        }
    for (size_t k = 0; k < bs.size(); ++k) {
        uint32_t c = uint32_t(cs[k]);
        std::string u;
        if (c < 0x80) u = char(c);
        else { u += char(0xC0 | (c >> 6)); u += char(0x80 | (c & 0x3F)); }
        byte_map_[bs[k]] = u;
    }
    auto find = [&](const char* t) { auto it = vocab_.find(t); return it == vocab_.end() ? int64_t(-1) : it->second; };
    bos_ = find("<s>"); eos_ = find("</s>"); unk_ = find("<unk>");
    if (bos_ < 0 || eos_ < 0) throw std::runtime_error("vocab lacks <s> or </s>");
}

void BpeTokenizer::bpe(const std::string& word, std::vector<int64_t>& out) const {
    std::vector<std::string> sym;
    for (unsigned char b : word) sym.push_back(byte_map_[b]);
    while (sym.size() > 1) {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t k = 0; k + 1 < sym.size(); ++k) {
            auto it = ranks_.find(sym[k] + " " + sym[k + 1]);
            if (it != ranks_.end() && it->second < best) { best = it->second; at = k; }
        }
        if (best == INT_MAX) break;
        // merge every occurrence of this pair, left to right (as the reference implementation)
        const std::string a = sym[at], b = sym[at + 1];
        std::vector<std::string> next;
        for (size_t k = 0; k < sym.size();) {
            if (k + 1 < sym.size() && sym[k] == a && sym[k + 1] == b) { next.push_back(a + b); k += 2; }
            else next.push_back(sym[k++]);
        }
        sym.swap(next);
    }
    for (auto& s : sym) {
        auto it = vocab_.find(s);
        out.push_back(it == vocab_.end() ? unk_ : it->second);
    }
}

std::vector<int64_t> BpeTokenizer::encode(std::string_view utf8) const {
    std::vector<int64_t> ids{bos_};
    for (auto& w : pretokenize(utf8)) bpe(w, ids);
    if (ids.size() > max_len_ - 1) ids.resize(max_len_ - 1);
    ids.push_back(eos_);
    return ids;
}

}  // namespace clap
