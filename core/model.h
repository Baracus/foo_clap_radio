#pragma once
// One CLAP model folder: preprocessor config, front end, tokenizer, audio encoder (DirectML or CPU, single
// inference thread) and text encoder (always CPU, loaded on first use).
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "frontend.h"
#include "inference.h"
#include "tokenizer.h"

namespace clap {

class ClapModel {
public:
    // Falls back to the CPU provider if DirectML cannot be initialised; provider() tells which one runs.
    ClapModel(Ort::Env& env, const std::filesystem::path& dir, Provider audio_provider);

    const std::string& model_id() const { return model_id_; }  // folder name, stored with every vector
    const ClapFrontEnd& frontend() const { return fe_; }
    Provider provider() const { return audio_->provider(); }
    const std::string& fallback_reason() const { return fallback_reason_; }
    int dim() const { return int(audio_->dim()); }

    // mels: [n][frames][bands] -> L2-normalised embeddings [n][dim]. Not thread-safe (one Run at a time).
    std::vector<float> embed_mels(const float* mels, int64_t n);
    // L2-normalised text embedding. Thread-safe.
    std::vector<float> embed_text(const std::string& utf8);

private:
    std::filesystem::path dir_;
    Ort::Env& env_;
    std::string model_id_, fallback_reason_;
    ClapFrontEnd fe_;
    BpeTokenizer tok_;
    std::unique_ptr<AudioEncoder> audio_;
    std::unique_ptr<TextEncoder> text_;
    std::mutex text_mu_;
};

// Text side only (prompts): tokenizer + text encoder on the CPU. Thread-safe.
class ClapTextModel {
public:
    ClapTextModel(Ort::Env& env, const std::filesystem::path& dir, int intra_threads = 0);
    std::vector<float> embed(const std::string& utf8);  // L2-normalised

private:
    BpeTokenizer tok_;
    TextEncoder enc_;
    std::mutex mu_;
};

}  // namespace clap