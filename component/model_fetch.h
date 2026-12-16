#pragma once
// First-run model download: the ONNX export of laion/larger_clap_music_and_speech published by Xenova on Hugging
// Face, pinned to one commit and checked by SHA-256. It is numerically identical to our own dev-time export
// (golden fixtures: audio and text cosine 1.0000000, see docs/phase3-report.md).
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace clapradio {

struct ModelFile {
    const wchar_t* name;  // file name in the model folder
    const char* remote;   // path in the repository
    uint64_t size;
    const char* sha256;
};

const std::vector<ModelFile>& model_files();
uint64_t model_total_bytes();

// Downloads every missing file into dir (via <name>.part, resumed if present), verifying size and SHA-256.
// progress(bytes_done_all_files, bytes_total) is called from this thread. Throws on error or cancel.
void download_model(const std::filesystem::path& dir, const std::atomic<bool>& cancel,
                    const std::function<void(uint64_t, uint64_t)>& progress);

}  // namespace clapradio
