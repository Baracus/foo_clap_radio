#pragma once
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace test {

namespace fs = std::filesystem;

inline fs::path source_dir() { return fs::path(CLAP_SOURCE_DIR); }
inline fs::path fixtures(const std::string& model) { return source_dir() / "tests" / "fixtures" / model; }
inline fs::path models(const std::string& model) { return source_dir() / "models" / model; }
inline bool have_model(const std::string& model) { return fs::exists(models(model) / "audio_encoder.onnx"); }

template <class T>
std::vector<T> read_raw(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::vector<T> v(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
    return v;
}

Ort::Env& env();     // ONNX Runtime loaded once by full path from <exe dir>\ort
bool have_dml();     // DirectML session can be created

// The model whose fixtures the tests use; both Phase 0 models have fixtures.
inline const char* kModels[] = {"larger_clap_music_and_speech", "larger_clap_music"};

}  // namespace test
