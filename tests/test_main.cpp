#define CATCH_CONFIG_RUNNER
#include <catch_amalgamated.hpp>

#include <memory>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "inference.h"
#include "test_util.h"

namespace test {

Ort::Env& env() {
    static std::unique_ptr<Ort::Env> e = [] {
        wchar_t b[MAX_PATH * 2];
        GetModuleFileNameW(nullptr, b, DWORD(std::size(b)));
        auto ort = fs::path(b).parent_path() / "ort";
        clap::init_runtime(ort, ort, true);
        return std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "clap-radio-tests");
    }();
    return *e;
}

bool have_dml() {
    static int ok = -1;
    if (ok < 0) {
        try {
            clap::AudioEncoder a(env(), models(kModels[0]) / "audio_encoder.onnx", clap::Provider::DirectML);
            ok = 1;
        } catch (...) {
            ok = 0;
        }
    }
    return ok == 1;
}

}  // namespace test

int main(int argc, char* argv[]) {
    SetConsoleOutputCP(CP_UTF8);
    return Catch::Session().run(argc, argv);
}
