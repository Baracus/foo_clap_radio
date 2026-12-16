#include "model.h"

#include <fstream>

#include <nlohmann/json.hpp>

#include "vecmath.h"

namespace clap {

namespace {
size_t max_length(const std::filesystem::path& dir) {
    std::ifstream f(dir / "tokenizer_config.json");
    if (!f) return 512;
    auto j = nlohmann::json::parse(f, nullptr, false);
    if (j.is_discarded() || !j.contains("model_max_length") || !j["model_max_length"].is_number_integer()) return 512;
    return std::min<size_t>(j["model_max_length"].get<size_t>(), 512);
}
}  // namespace

ClapModel::ClapModel(Ort::Env& env, const std::filesystem::path& dir, Provider p)
    : dir_(dir),
      env_(env),
      model_id_(reinterpret_cast<const char*>(dir.filename().u8string().c_str())),
      fe_(FrontEndConfig::load(dir / "preprocessor_config.json")),
      tok_(dir / "vocab.json", dir / "merges.txt", max_length(dir)) {
    if (p == Provider::DirectML) {
        try {
            audio_ = std::make_unique<AudioEncoder>(env, dir / "audio_encoder.onnx", Provider::DirectML);
        } catch (const std::exception& e) {
            fallback_reason_ = e.what();
        }
    }
    if (!audio_) audio_ = std::make_unique<AudioEncoder>(env, dir / "audio_encoder.onnx", Provider::Cpu);
}

std::vector<float> ClapModel::embed_mels(const float* mels, int64_t n) {
    const auto& c = fe_.config();
    auto e = audio_->run(mels, n, c.num_frames(), c.feature_size);
    const size_t d = e.size() / size_t(n);
    for (int64_t i = 0; i < n; ++i) normalize(e.data() + size_t(i) * d, d);
    return e;
}

std::vector<float> ClapModel::embed_text(const std::string& utf8) {
    std::lock_guard l(text_mu_);
    if (!text_) text_ = std::make_unique<TextEncoder>(env_, dir_ / "text_encoder.onnx", Provider::Cpu);
    auto e = text_->run(tok_.encode(utf8));
    normalize(e.data(), e.size());
    return e;
}

ClapTextModel::ClapTextModel(Ort::Env& env, const std::filesystem::path& dir, int intra_threads)
    : tok_(dir / "vocab.json", dir / "merges.txt", max_length(dir)),
      enc_(env, dir / "text_encoder.onnx", Provider::Cpu, intra_threads) {}

std::vector<float> ClapTextModel::embed(const std::string& utf8) {
    std::lock_guard l(mu_);
    auto e = enc_.run(tok_.encode(utf8));
    normalize(e.data(), e.size());
    return e;
}

}  // namespace clap