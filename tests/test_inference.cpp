#include <catch_amalgamated.hpp>
#include <nlohmann/json.hpp>

#include "audio_io.h"
#include "inference.h"
#include "model.h"
#include "test_util.h"

using namespace clap;

namespace {
void check_model(const char* model, Provider p) {
    auto fx = test::fixtures(model);
    ClapModel m(test::env(), test::models(model), p);
    REQUIRE(m.provider() == p);
    REQUIRE(m.dim() == 512);
    auto man = nlohmann::json::parse(std::ifstream(fx / "manifest.json"));
    const auto& cfg = m.frontend().config();
    const size_t mel_size = size_t(cfg.num_frames()) * cfg.feature_size;

    // batch all clips through the C++ front end at once
    std::vector<float> mels;
    std::vector<std::vector<float>> refs;
    for (auto& c : man["clips"]) {
        const std::string name = c["name"];
        auto a = decode_range(fx / (name + ".wav"), 0, 0);
        auto mel = m.frontend().compute(a.interleaved);
        mels.insert(mels.end(), mel.begin(), mel.end());
        refs.push_back(test::read_raw<float>(fx / (name + ".emb.f32")));
    }
    auto e = m.embed_mels(mels.data(), int64_t(refs.size()));
    for (size_t i = 0; i < refs.size(); ++i) {
        INFO("clip " << i);
        CHECK(cosine(e.data() + i * 512, refs[i].data(), 512) >= 0.999);
        CHECK(cosine(e.data() + i * 512, refs[i].data(), 512) >= 0.99999);  // observed: 1 - 2e-12
    }
    (void)mel_size;

    // end to end: native-rate multichannel source -> downmix -> r8brain -> front end -> encoder
    for (auto& c : man["clips"]) {
        if (c.value("origin", "").rfind("source", 0) != 0) continue;
        const std::string name = c["name"];
        INFO(name);
        auto a = decode_range(fx / (name + "_src.wav"), 0, 0);
        auto y = resample(downmix(a), a.sample_rate, cfg.sampling_rate);
        const size_t off = size_t(std::llround(double(c["src_offset_s"]) * cfg.sampling_rate));
        std::vector<float> clip(y.begin() + long(off), y.begin() + long(off) + cfg.nb_max_samples);
        auto mel = m.frontend().compute(clip);
        auto emb = m.embed_mels(mel.data(), 1);
        auto ref = test::read_raw<float>(fx / (name + ".emb.f32"));
        CHECK(cosine(emb.data(), ref.data(), 512) >= 0.999);
    }
}
}  // namespace

TEST_CASE("audio embeddings match PyTorch on CPU", "[inference][fixtures]") {
    for (const char* model : test::kModels) {
        if (!test::have_model(model)) continue;
        DYNAMIC_SECTION(model) { check_model(model, Provider::Cpu); }
    }
}

TEST_CASE("audio embeddings match PyTorch on DirectML", "[inference][fixtures][dml]") {
    if (!test::have_model(test::kModels[0])) SKIP("model files not present");
    if (!test::have_dml()) SKIP("DirectML not available");
    check_model(test::kModels[0], Provider::DirectML);
}

TEST_CASE("text embeddings match PyTorch", "[inference][fixtures]") {
    const char* model = test::kModels[0];
    if (!test::have_model(model)) SKIP("model files not present");
    ClapModel m(test::env(), test::models(model), Provider::Cpu);
    auto fx = test::fixtures(model);
    auto man = nlohmann::json::parse(std::ifstream(fx / "manifest.json"));
    for (auto& p : man["prompts"]) {
        INFO(p["text"].get<std::string>());
        auto e = m.embed_text(p["text"].get<std::string>());
        auto ref = test::read_raw<float>(fx / (p["name"].get<std::string>() + ".emb.f32"));
        CHECK(cosine(e.data(), ref.data(), 512) >= 0.999);
    }
}

TEST_CASE("runtime DLLs come from the bundled folder, never System32", "[inference]") {
    (void)test::env();
    for (auto name : {L"onnxruntime.dll", L"DirectML.dll"}) {
        auto paths = loaded_module_paths(name);
        REQUIRE(paths.size() == 1);
        CHECK(_wcsnicmp(paths[0].c_str(), L"C:\\Windows", 10) != 0);
    }
}
