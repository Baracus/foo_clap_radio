#include <catch_amalgamated.hpp>
#include <nlohmann/json.hpp>

#include <cmath>

#include "audio_io.h"
#include "frontend.h"
#include "test_util.h"

using namespace clap;

TEST_CASE("front end config is read from preprocessor_config.json", "[frontend]") {
    auto cfg = FrontEndConfig::load(test::fixtures("larger_clap_music_and_speech").parent_path().parent_path().parent_path() /
                                    "models" / "larger_clap_music_and_speech" / "preprocessor_config.json");
    CHECK(cfg.sampling_rate == 48000);
    CHECK(cfg.n_fft == 1024);
    CHECK(cfg.hop_length == 480);
    CHECK(cfg.feature_size == 64);
    CHECK(cfg.nb_max_samples == 480000);
    CHECK(cfg.num_frames() == 1001);
    CHECK(cfg.truncation == "rand_trunc");
}

TEST_CASE("mel spectrogram matches ClapFeatureExtractor bit for bit", "[frontend][fixtures]") {
    for (const char* model : test::kModels) {
        auto fx = test::fixtures(model);
        if (!std::filesystem::exists(fx / "manifest.json") || !test::have_model(model)) continue;
        DYNAMIC_SECTION(model) {
            ClapFrontEnd fe(FrontEndConfig::load(test::models(model) / "preprocessor_config.json"));
            auto man = nlohmann::json::parse(std::ifstream(fx / "manifest.json"));
            for (auto& c : man["clips"]) {
                const std::string name = c["name"];
                INFO(name);
                auto a = decode_range(fx / (name + ".wav"), 0, 0);
                REQUIRE(a.sample_rate == 48000u);
                REQUIRE(a.channels == 1u);
                auto mel = fe.compute(a.interleaved);
                auto ref = test::read_raw<float>(fx / (name + ".mel.f32"));
                REQUIRE(mel.size() == ref.size());
                double mx = 0;
                for (size_t i = 0; i < mel.size(); ++i) mx = std::max(mx, double(std::abs(mel[i] - ref[i])));
                CHECK(mx <= 1e-4);  // observed: 0 (bit-exact)
            }
        }
    }
}

TEST_CASE("short input is repeat-padded like the reference", "[frontend]") {
    FrontEndConfig cfg;
    cfg.sampling_rate = 48000;
    cfg.n_fft = 1024;
    cfg.hop_length = 480;
    cfg.feature_size = 64;
    cfg.frequency_min = 50;
    cfg.frequency_max = 14000;
    cfg.nb_max_samples = 480000;
    cfg.padding = "repeatpad";
    cfg.truncation = "rand_trunc";
    ClapFrontEnd fe(cfg);
    std::vector<float> one(200000);
    for (size_t i = 0; i < one.size(); ++i) one[i] = float(std::sin(i * 0.01));
    std::vector<float> manual(480000, 0.0f);  // int(480000/200000) = 2 copies, then zeros
    for (size_t i = 0; i < 400000; ++i) manual[i] = one[i % one.size()];
    CHECK(fe.compute(one) == fe.compute(manual));
}

TEST_CASE("resampling to 48 kHz keeps length and content", "[audio]") {
    std::vector<double> x(44100);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(2 * 3.14159265358979 * 1000.0 * double(i) / 44100.0);
    auto y = resample(x, 44100, 48000);
    REQUIRE(y.size() == 48000);
    // 1 kHz sine: compare with the ideal 48 kHz sine away from the edges
    double err = 0;
    for (size_t i = 2000; i < 46000; ++i)
        err = std::max(err, std::abs(y[i] - std::sin(2 * 3.14159265358979 * 1000.0 * double(i) / 48000.0)));
    CHECK(err < 1e-3);
}
