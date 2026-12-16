#include "frontend.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace clap {

FrontEndConfig FrontEndConfig::load(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    nlohmann::json j = nlohmann::json::parse(f);
    FrontEndConfig c;
    c.sampling_rate = j.at("sampling_rate").get<int>();
    c.n_fft = j.value("n_fft", j.value("fft_window_size", 0));
    if (j.contains("fft_window_size") && j["fft_window_size"].get<int>() != c.n_fft)
        throw std::runtime_error("fft_window_size != n_fft is not supported");
    c.hop_length = j.at("hop_length").get<int>();
    c.feature_size = j.at("feature_size").get<int>();
    c.frequency_min = j.at("frequency_min").get<double>();
    c.frequency_max = j.at("frequency_max").get<double>();
    c.nb_max_samples = j.at("nb_max_samples").get<int>();
    c.padding = j.value("padding", "repeatpad");
    c.truncation = j.value("truncation", "rand_trunc");
    if (c.truncation != "rand_trunc") throw std::runtime_error("only truncation=rand_trunc (unfused) is supported");
    if (!j["top_db"].is_null()) throw std::runtime_error("top_db is not supported");
    if (j.contains("nb_frequency_bins") && j["nb_frequency_bins"].get<int>() != c.n_fft / 2 + 1)
        throw std::runtime_error("nb_frequency_bins mismatch");
    if ((c.n_fft & (c.n_fft - 1)) != 0) throw std::runtime_error("n_fft must be a power of two");
    return c;
}

namespace {
// Slaney mel scale, as transformers.audio_utils.hertz_to_mel / mel_to_hertz with mel_scale="slaney"
double hz_to_mel(double f) {
    const double logstep = 27.0 / std::log(6.4);
    return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) * logstep : 3.0 * f / 200.0;
}
double mel_to_hz(double m) {
    const double logstep = std::log(6.4) / 27.0;
    return m >= 15.0 ? 1000.0 * std::exp(logstep * (m - 15.0)) : 200.0 * m / 3.0;
}
// numpy.linspace semantics (last element exact)
std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> v(n);
    const double step = (b - a) / (n - 1);
    for (int i = 0; i < n; ++i) v[i] = a + i * step;
    v[n - 1] = b;
    return v;
}
}  // namespace

ClapFrontEnd::ClapFrontEnd(const FrontEndConfig& cfg) : cfg_(cfg) {
    const int N = cfg_.n_fft;
    n_bins_ = N / 2 + 1;
    window_.resize(N);
    for (int n = 0; n < N; ++n)  // np.hanning(N + 1)[:-1]
        window_[n] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * n / N);

    const int F = cfg_.feature_size;
    auto fft_freqs = linspace(0.0, double(cfg_.sampling_rate / 2), n_bins_);
    auto mels = linspace(hz_to_mel(cfg_.frequency_min), hz_to_mel(cfg_.frequency_max), F + 2);
    std::vector<double> ff(F + 2);
    for (int i = 0; i < F + 2; ++i) ff[i] = mel_to_hz(mels[i]);
    mel_.assign(size_t(n_bins_) * F, 0.0);
    for (int i = 0; i < n_bins_; ++i) {
        for (int j = 0; j < F; ++j) {
            double down = -(ff[j] - fft_freqs[i]) / (ff[j + 1] - ff[j]);
            double up = (ff[j + 2] - fft_freqs[i]) / (ff[j + 2] - ff[j + 1]);
            double w = std::max(0.0, std::min(down, up));
            w *= 2.0 / (ff[j + 2] - ff[j]);  // slaney norm
            mel_[size_t(i) * F + j] = w;
        }
    }

    cos_.resize(N / 2);
    sin_.resize(N / 2);
    for (int k = 0; k < N / 2; ++k) {
        cos_[k] = std::cos(2.0 * std::numbers::pi * k / N);
        sin_[k] = -std::sin(2.0 * std::numbers::pi * k / N);
    }
    int bits = 0;
    while ((1 << bits) < N) ++bits;
    bitrev_.resize(N);
    for (int i = 0; i < N; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
        bitrev_[i] = r;
    }
}

void ClapFrontEnd::fft(std::vector<double>& re, std::vector<double>& im) const {
    const int N = cfg_.n_fft;
    for (int i = 0; i < N; ++i)
        if (i < bitrev_[i]) {
            std::swap(re[i], re[bitrev_[i]]);
            std::swap(im[i], im[bitrev_[i]]);
        }
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1, step = N / len;
        for (int s = 0; s < N; s += len)
            for (int k = 0; k < half; ++k) {
                const double wr = cos_[k * step], wi = sin_[k * step];
                const int a = s + k, b = a + half;
                const double tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
    }
}

void ClapFrontEnd::compute(const float* in, size_t n_in, float* out) const {
    const size_t L = size_t(cfg_.nb_max_samples);
    const int N = cfg_.n_fft, hop = cfg_.hop_length, F = cfg_.feature_size, T = cfg_.num_frames();

    // 1. exact-length clip (float64, as the reference promotes to float64)
    std::vector<double> x(L, 0.0);
    if (n_in >= L) {
        for (size_t i = 0; i < L; ++i) x[i] = in[i];
    } else if (n_in > 0) {
        size_t filled = n_in;
        if (cfg_.padding == "repeatpad") filled = (L / n_in) * n_in;  // tile int(L/n) times, then zero pad
        else if (cfg_.padding == "repeat") filled = L;                // tile n+1 times, cut to L
        for (size_t i = 0; i < filled; ++i) x[i] = in[i % n_in];
    }

    // 2. reflect pad by n_fft/2 on both sides (numpy mode="reflect": edge sample not repeated)
    const size_t P = size_t(N / 2);
    std::vector<double> xp(L + 2 * P);
    for (size_t i = 0; i < L; ++i) xp[P + i] = x[i];
    for (size_t i = 0; i < P; ++i) {
        xp[P - 1 - i] = x[i + 1];
        xp[P + L + i] = x[L - 2 - i];
    }

    // 3. STFT -> power (via complex64, as the reference stores the STFT) -> Slaney mel -> dB
    std::vector<double> re(N), im(N), power(n_bins_);
    for (int t = 0; t < T; ++t) {
        const double* fr = xp.data() + size_t(t) * hop;
        for (int i = 0; i < N; ++i) {
            re[i] = fr[i] * window_[i];
            im[i] = 0.0;
        }
        fft(re, im);
        for (int k = 0; k < n_bins_; ++k) {
            const double r = double(float(re[k])), m = double(float(im[k]));
            power[k] = r * r + m * m;
        }
        float* o = out + size_t(t) * F;
        for (int j = 0; j < F; ++j) {
            double acc = 0.0;
            for (int k = 0; k < n_bins_; ++k) acc += mel_[size_t(k) * F + j] * power[k];
            acc = std::max(1e-10, acc);
            o[j] = float(10.0 * std::log10(acc));
        }
    }
}

std::vector<float> ClapFrontEnd::compute(const std::vector<float>& wave) const {
    std::vector<float> out(size_t(cfg_.num_frames()) * cfg_.feature_size);
    compute(wave.data(), wave.size(), out.data());
    return out;
}

}  // namespace clap
