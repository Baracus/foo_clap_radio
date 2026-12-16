#pragma once
// ONNX Runtime loaded at run time by full path (never from System32 or the search path), with the
// CPU or DirectML execution provider. Requires ORT_API_MANUAL_INIT (set by the build).
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace clap {

struct RuntimeInfo {
    std::wstring ort_path, dml_path;
    std::string ort_version, dml_file_version, ort_file_version;
};

// Loads <dir>/DirectML.dll (if load_dml) then <dir>/onnxruntime.dll by full path and initialises the C++ API.
// Call once per process before creating sessions.
RuntimeInfo init_runtime(const std::filesystem::path& ort_dir, const std::filesystem::path& dml_dir, bool load_dml);

// Full paths of loaded modules whose file name matches (case-insensitive), e.g. "onnxruntime.dll"
std::vector<std::wstring> loaded_module_paths(const std::wstring& file_name);

enum class Provider { Cpu, DirectML };

class Encoder {
public:
    Encoder(Ort::Env& env, const std::filesystem::path& model, Provider p, int intra_threads = 0);
    std::string describe() const;
    Provider provider() const { return provider_; }

protected:
    Ort::Session session_{nullptr};
    Provider provider_;
};

class AudioEncoder : public Encoder {
public:
    using Encoder::Encoder;
    // mel: [batch][frames][bands] -> [batch][dim]
    std::vector<float> run(const float* mel, int64_t batch, int64_t frames, int64_t bands);
    int64_t dim() const;
};

class TextEncoder : public Encoder {
public:
    using Encoder::Encoder;
    std::vector<float> run(const std::vector<int64_t>& ids);  // one prompt -> [dim]
};

void l2_normalize(float* v, size_t n);
double cosine(const float* a, const float* b, size_t n);

}  // namespace clap
