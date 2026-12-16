#include <catch_amalgamated.hpp>
#include <nlohmann/json.hpp>

#include "test_util.h"
#include "tokenizer.h"

using namespace clap;

TEST_CASE("tokens match RobertaTokenizer on all fixture prompts", "[tokenizer][fixtures]") {
    for (const char* model : test::kModels) {
        auto fx = test::fixtures(model);
        auto md = test::models(model);
        if (!std::filesystem::exists(fx / "manifest.json") || !std::filesystem::exists(md / "vocab.json")) continue;
        DYNAMIC_SECTION(model) {
            BpeTokenizer tok(md / "vocab.json", md / "merges.txt", 512);
            auto man = nlohmann::json::parse(std::ifstream(fx / "manifest.json"));
            REQUIRE(man["prompts"].size() == 20);
            for (auto& p : man["prompts"]) {
                const std::string text = p["text"];
                INFO(text);
                CHECK(tok.encode(text) == p["ids"].get<std::vector<int64_t>>());
                CHECK(test::read_raw<int64_t>(fx / (p["name"].get<std::string>() + ".ids.i64")) ==
                      p["ids"].get<std::vector<int64_t>>());
            }
        }
    }
}

TEST_CASE("pre-tokenizer follows the GPT-2 pattern", "[tokenizer]") {
    using V = std::vector<std::string>;
    CHECK(BpeTokenizer::pretokenize("don't stop") == V{"don", "'t", " stop"});
    CHECK(BpeTokenizer::pretokenize("a  b") == V{"a", " ", " b"});
    CHECK(BpeTokenizer::pretokenize("x\t\ty") == V{"x", "\t", "\t", "y"});
    CHECK(BpeTokenizer::pretokenize("end   ") == V{"end", "   "});
    CHECK(BpeTokenizer::pretokenize("1979!!") == V{"1979", "!!"});
    CHECK(BpeTokenizer::pretokenize("caf\xC3\xA9 jazz") == V{"caf\xC3\xA9", " jazz"});
}

TEST_CASE("long prompts are truncated to the model length", "[tokenizer]") {
    auto md = test::models(test::kModels[0]);
    if (!std::filesystem::exists(md / "vocab.json")) SKIP("model files not present");
    BpeTokenizer tok(md / "vocab.json", md / "merges.txt", 16);
    std::string s;
    for (int i = 0; i < 100; ++i) s += "word ";
    auto ids = tok.encode(s);
    CHECK(ids.size() == 16);
    CHECK(ids.front() == 0);
    CHECK(ids.back() == 2);
}
