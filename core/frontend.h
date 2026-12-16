#pragma once
// C++ port of Hugging Face ClapFeatureExtractor, unfused path (truncation = rand_trunc, Slaney mel filterbank).
// All parameters come from the model's preprocessor_config.json.
#include <filesystem>
#include <string>
#include <vector>

namespace clap {

struct FrontEndConfig {
    int sampling_rate = 0;
    int n_fft = 0;
    int hop_length = 0;
    int feature_size = 0;      // mel bands
    double frequency_min = 0;
    double frequency_max = 0;
    int nb_max_samples = 0;    // samples per clip
    std::string padding;       // "repeatpad" | "repeat" | other = zero pad
    std::string truncation;    // must be "rand_trunc"

    static FrontEndConfig load(const std::filesystem::path& preprocessor_config_json);
    int num_frames() const { return nb_max_samples / hop_length + 1; }
};

class ClapFrontEnd {
public:
    explicit ClapFrontEnd(const FrontEndConfig& cfg);
    const FrontEndConfig& config() const { return cfg_; }

    // mono waveform at cfg.sampling_rate; output is [num_frames][feature_size] row-major (log-mel in dB).
    // Longer input is cut to its first nb_max_samples (callers must pass exact-length clips: rand_trunc would crop at
    // a random offset); shorter input is padded as configured.
    void compute(const float* wave, size_t n, float* out) const;
    std::vector<float> compute(const std::vector<float>& wave) const;

    static constexpr int kVersion = 1;  // bump on any change that alters output

private:
    void fft(std::vector<double>& re, std::vector<double>& im) const;
    FrontEndConfig cfg_;
    std::vector<double> window_;  // periodic Hann
    std::vector<double> mel_;     // [n_bins][feature_size]
    std::vector<double> cos_, sin_;
    std::vector<int> bitrev_;
    int n_bins_ = 0;
};

}  // namespace clap
