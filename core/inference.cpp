#include "inference.h"

#include <cmath>
#include <sstream>
#include <stdexcept>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include <dml_provider_factory.h>

#pragma comment(lib, "version.lib")

namespace clap {

namespace {
std::string file_version(const std::wstring& path) {
    DWORD h = 0, sz = GetFileVersionInfoSizeW(path.c_str(), &h);
    if (!sz) return "?";
    std::vector<char> buf(sz);
    if (!GetFileVersionInfoW(path.c_str(), 0, sz, buf.data())) return "?";
    struct LangCp { WORD lang, cp; }* tr = nullptr;
    UINT len = 0;
    if (VerQueryValueW(buf.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&tr), &len) && len >= 4) {
        wchar_t key[64];
        swprintf_s(key, L"\\StringFileInfo\\%04x%04x\\FileVersion", tr->lang, tr->cp);
        wchar_t* s = nullptr;
        if (VerQueryValueW(buf.data(), key, reinterpret_cast<void**>(&s), &len) && s) {
            std::wstring w(s);
            return std::string(w.begin(), w.end());
        }
    }
    return "?";
}

std::wstring module_path(HMODULE m) {
    wchar_t buf[MAX_PATH * 2];
    DWORD n = GetModuleFileNameW(m, buf, DWORD(std::size(buf)));
    return std::wstring(buf, n);
}

HMODULE load_full_path(const std::filesystem::path& p) {
    if (!std::filesystem::exists(p)) throw std::runtime_error("missing " + p.string());
    // LOAD_WITH_ALTERED_SEARCH_PATH: dependencies of this DLL resolve from its own folder first
    HMODULE m = LoadLibraryExW(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!m) throw std::runtime_error("LoadLibraryExW failed for " + p.string() + " (error " +
                                     std::to_string(GetLastError()) + ")");
    return m;
}
}  // namespace

std::vector<std::wstring> loaded_module_paths(const std::wstring& name) {
    std::vector<std::wstring> out;
    HMODULE mods[1024];
    DWORD needed = 0;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &needed)) return out;
    for (DWORD i = 0; i < needed / sizeof(HMODULE); ++i) {
        std::wstring p = module_path(mods[i]);
        std::wstring f = std::filesystem::path(p).filename().wstring();
        if (_wcsicmp(f.c_str(), name.c_str()) == 0) out.push_back(p);
    }
    return out;
}

RuntimeInfo init_runtime(const std::filesystem::path& ort_dir, const std::filesystem::path& dml_dir, bool load_dml) {
    RuntimeInfo info;
    if (load_dml) {
        HMODULE d = load_full_path(dml_dir / L"DirectML.dll");  // before onnxruntime.dll imports it by name
        info.dml_path = module_path(d);
        info.dml_file_version = file_version(info.dml_path);
    }
    HMODULE o = load_full_path(ort_dir / L"onnxruntime.dll");
    info.ort_path = module_path(o);
    info.ort_file_version = file_version(info.ort_path);
    using GetApiBase = const OrtApiBase*(ORT_API_CALL*)();
    auto get = reinterpret_cast<GetApiBase>(GetProcAddress(o, "OrtGetApiBase"));
    if (!get) throw std::runtime_error("OrtGetApiBase not exported");
    const OrtApiBase* base = get();
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api) throw std::runtime_error("onnxruntime.dll does not support ORT_API_VERSION " +
                                       std::to_string(ORT_API_VERSION));
    Ort::InitApi(api);
    info.ort_version = base->GetVersionString();
    return info;
}

Encoder::Encoder(Ort::Env& env, const std::filesystem::path& model, Provider p, int intra_threads) : provider_(p) {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (intra_threads > 0) so.SetIntraOpNumThreads(intra_threads);
    if (p == Provider::DirectML) {
        so.DisableMemPattern();
        so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        const OrtDmlApi* dml = nullptr;
        Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION,
                                                                reinterpret_cast<const void**>(&dml)));
        if (!dml) throw std::runtime_error("DirectML provider API not available");
        Ort::ThrowOnError(dml->SessionOptionsAppendExecutionProvider_DML(so, 0));
    }
    session_ = Ort::Session(env, model.c_str(), so);
}

std::string Encoder::describe() const {
    std::ostringstream s;
    Ort::AllocatorWithDefaultOptions a;
    auto shape_str = [](const std::vector<int64_t>& v) {
        std::string r = "[";
        for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + (v[i] < 0 ? std::string("?") : std::to_string(v[i]));
        return r + "]";
    };
    for (size_t i = 0; i < session_.GetInputCount(); ++i)
        s << "  in  " << session_.GetInputNameAllocated(i, a).get() << " "
          << shape_str(session_.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()) << "\n";
    for (size_t i = 0; i < session_.GetOutputCount(); ++i)
        s << "  out " << session_.GetOutputNameAllocated(i, a).get() << " "
          << shape_str(session_.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape()) << "\n";
    return s.str();
}

int64_t AudioEncoder::dim() const {
    return session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape().back();
}

std::vector<float> AudioEncoder::run(const float* mel, int64_t batch, int64_t frames, int64_t bands) {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t shape[4] = {batch, 1, frames, bands};
    auto in = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(mel), size_t(batch * frames * bands), shape, 4);
    const char* in_names[] = {"input_features"};
    const char* out_names[] = {"audio_embeds"};
    auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    auto n = out[0].GetTensorTypeAndShapeInfo().GetElementCount();
    const float* p = out[0].GetTensorData<float>();
    return std::vector<float>(p, p + n);
}

std::vector<float> TextEncoder::run(const std::vector<int64_t>& ids) {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> mask(ids.size(), 1);
    int64_t shape[2] = {1, int64_t(ids.size())};
    Ort::Value in[2] = {
        Ort::Value::CreateTensor<int64_t>(mem, const_cast<int64_t*>(ids.data()), ids.size(), shape, 2),
        Ort::Value::CreateTensor<int64_t>(mem, mask.data(), mask.size(), shape, 2)};
    const char* in_names[] = {"input_ids", "attention_mask"};
    const char* out_names[] = {"text_embeds"};
    // Some exports (e.g. the Xenova ONNX files) take input_ids only; a single unpadded prompt has an all-ones mask anyway
    const size_t n_in = session_.GetInputCount() >= 2 ? 2 : 1;
    auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, in, n_in, out_names, 1);
    auto n = out[0].GetTensorTypeAndShapeInfo().GetElementCount();
    const float* p = out[0].GetTensorData<float>();
    return std::vector<float>(p, p + n);
}

void l2_normalize(float* v, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += double(v[i]) * v[i];
    const double inv = s > 0 ? 1.0 / std::sqrt(s) : 0.0;
    for (size_t i = 0; i < n; ++i) v[i] = float(v[i] * inv);
}

double cosine(const float* a, const float* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
    }
    return (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : (aa == bb ? 1.0 : 0.0);
}

}  // namespace clap
