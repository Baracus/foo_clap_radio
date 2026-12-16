#pragma once
// RoBERTa byte-level BPE tokenizer (as Hugging Face RobertaTokenizer with add_prefix_space=false),
// built from the model's vocab.json and merges.txt.
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace clap {

class BpeTokenizer {
public:
    BpeTokenizer(const std::filesystem::path& vocab_json, const std::filesystem::path& merges_txt,
                 size_t model_max_length = 512);

    // UTF-8 text -> <s> ids </s>, truncated to model_max_length
    std::vector<int64_t> encode(std::string_view utf8) const;

    // pre-tokenizer split (GPT-2 pattern), exposed for tests
    static std::vector<std::string> pretokenize(std::string_view utf8);

private:
    void bpe(const std::string& word, std::vector<int64_t>& out) const;
    std::unordered_map<std::string, int64_t> vocab_;
    std::unordered_map<std::string, int> ranks_;
    std::string byte_map_[256];
    int64_t bos_ = 0, eos_ = 2, unk_ = 3;
    size_t max_len_;
};

}  // namespace clap
