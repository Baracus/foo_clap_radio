#include "audio_io.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#define DR_WAV_IMPLEMENTATION
#include <dr_wav.h>
#define DR_FLAC_IMPLEMENTATION
#include <dr_flac.h>
#define DR_MP3_IMPLEMENTATION
#include <dr_mp3.h>

#include <CDSPResampler.h>

namespace clap {

namespace {
std::wstring ext_of(const std::filesystem::path& p) {
    std::wstring e = p.extension().wstring();
    std::transform(e.begin(), e.end(), e.begin(), ::towlower);
    return e;
}

template <class Seek, class Read, class Close>
DecodedAudio decode_generic(unsigned ch, unsigned sr, uint64_t total, double start_s, double len_s, Seek seek, Read read,
                            Close close) {
    DecodedAudio a;
    a.channels = ch;
    a.sample_rate = sr;
    a.duration_s = double(total) / sr;
    uint64_t f0 = uint64_t(std::max(0.0, start_s) * sr);
    if (f0 > total) f0 = total;
    uint64_t nf = len_s > 0 ? uint64_t(std::llround(len_s * sr)) : total - f0;
    nf = std::min<uint64_t>(nf, total - f0);
    if (f0 > 0 && !seek(f0)) {
        close();
        throw std::runtime_error("seek failed");
    }
    a.interleaved.resize(size_t(nf) * ch);
    uint64_t got = read(nf, a.interleaved.data());
    a.interleaved.resize(size_t(got) * ch);
    close();
    return a;
}
}  // namespace

std::filesystem::path win_long_path(const std::filesystem::path& p) {
    const std::wstring& w = p.native();
    if (w.size() < 240 || w.rfind(L"\\\\?\\", 0) == 0 || !p.is_absolute()) return p;
    std::wstring s = w;
    std::replace(s.begin(), s.end(), L'/', L'\\');
    if (s.rfind(L"\\\\", 0) == 0) return std::filesystem::path(L"\\\\?\\UNC\\" + s.substr(2));
    return std::filesystem::path(L"\\\\?\\" + s);
}

DecodedAudio decode_range(const std::filesystem::path& p_in, double start_s, double len_s) {
    const auto p = win_long_path(p_in);
    const auto e = ext_of(p);
    if (e == L".wav") {
        drwav w;
        if (!drwav_init_file_w(&w, p.c_str(), nullptr)) throw std::runtime_error("cannot open wav");
        return decode_generic(
            w.channels, w.sampleRate, w.totalPCMFrameCount, start_s, len_s,
            [&](uint64_t f) { return drwav_seek_to_pcm_frame(&w, f) == DRWAV_TRUE; },
            [&](uint64_t n, float* o) { return drwav_read_pcm_frames_f32(&w, n, o); }, [&] { drwav_uninit(&w); });
    }
    if (e == L".flac") {
        drflac* f = drflac_open_file_w(p.c_str(), nullptr);
        if (!f) throw std::runtime_error("cannot open flac");
        return decode_generic(
            f->channels, f->sampleRate, f->totalPCMFrameCount, start_s, len_s,
            [&](uint64_t x) { return drflac_seek_to_pcm_frame(f, x) == DRFLAC_TRUE; },
            [&](uint64_t n, float* o) { return drflac_read_pcm_frames_f32(f, n, o); }, [&] { drflac_close(f); });
    }
    if (e == L".mp3") {
        drmp3 m;
        if (!drmp3_init_file_w(&m, p.c_str(), nullptr)) throw std::runtime_error("cannot open mp3");
        uint64_t total = drmp3_get_pcm_frame_count(&m);
        return decode_generic(
            m.channels, m.sampleRate, total, start_s, len_s,
            [&](uint64_t x) { return drmp3_seek_to_pcm_frame(&m, x) == DRMP3_TRUE; },
            [&](uint64_t n, float* o) { return drmp3_read_pcm_frames_f32(&m, n, o); }, [&] { drmp3_uninit(&m); });
    }
    throw std::runtime_error("unsupported format");
}

double file_duration(const std::filesystem::path& p) { return decode_range(p, 0, 1e-9).duration_s; }

std::vector<double> downmix(const DecodedAudio& a) {
    const size_t n = a.channels ? a.interleaved.size() / a.channels : 0;
    std::vector<double> m(n);
    for (size_t i = 0; i < n; ++i) {
        double s = 0;
        for (unsigned c = 0; c < a.channels; ++c) s += a.interleaved[i * a.channels + c];
        m[i] = s / a.channels;
    }
    return m;
}

std::vector<float> resample(const std::vector<double>& x, double src, double dst) {
    if (src == dst) return std::vector<float>(x.begin(), x.end());
    const int out_len = int(std::llround(double(x.size()) * dst / src));
    std::vector<double> in(x), out(out_len);
    r8b::CDSPResampler24 rs(src, dst, 1 << 14);
    rs.oneshot(in.data(), int(in.size()), out.data(), out_len);
    return std::vector<float>(out.begin(), out.end());
}

std::vector<std::vector<float>> extract_clips(const std::filesystem::path& p, int count, double clip_s, int dst_rate) {
    return extract_clips(
        file_duration(p), [&](double s, double len) { return decode_range(p, s, len); }, count, clip_s, dst_rate);
}

std::vector<std::vector<float>> extract_clips(double dur, const RangeDecoder& decode, int count, double clip_s,
                                              int dst_rate) {
    const size_t want = size_t(std::llround(clip_s * dst_rate));
    std::vector<std::vector<float>> clips;
    if (dur <= clip_s) {
        auto a = decode(0, 0);
        auto y = resample(downmix(a), a.sample_rate, dst_rate);
        if (y.size() > want) y.resize(want);
        clips.push_back(std::move(y));  // front end repeat-pads
        return clips;
    }
    const double margin = 0.25;  // resampler filter run-in, cropped afterwards
    for (int k = 1; k <= count; ++k) {
        double start = dur * k / (count + 1);  // clip starts at 20/40/60/80 % for count=4
        start = std::clamp(start, 0.0, dur - clip_s);
        const double s0 = std::max(0.0, start - margin);
        auto a = decode(s0, clip_s + (start - s0) + margin);
        auto y = resample(downmix(a), a.sample_rate, dst_rate);
        const size_t off = size_t(std::llround((start - s0) * dst_rate));
        std::vector<float> c(want, 0.0f);
        for (size_t i = 0; i < want && off + i < y.size(); ++i) c[i] = y[off + i];
        clips.push_back(std::move(c));
    }
    return clips;
}

}  // namespace clap
