#pragma once
// Spike-only audio input: WAV/FLAC/MP3 via dr_libs (foobar's input API replaces this in Phase 3),
// downmix to mono and resample with r8brain. Files are opened read-only.
#include <filesystem>
#include <functional>
#include <vector>

namespace clap {

struct DecodedAudio {
    std::vector<float> interleaved;
    unsigned channels = 0;
    unsigned sample_rate = 0;
    double duration_s = 0;  // whole file
};

// Decode [start_s, start_s + len_s) of a file (len_s <= 0: to the end).
DecodedAudio decode_range(const std::filesystem::path& p, double start_s, double len_s);
double file_duration(const std::filesystem::path& p);

// Absolute paths of MAX_PATH (260) or more get the \\?\ prefix so Win32 file APIs accept them.
std::filesystem::path win_long_path(const std::filesystem::path& p);

std::vector<double> downmix(const DecodedAudio& a);  // mean of channels
std::vector<float> resample(const std::vector<double>& x, double src_rate, double dst_rate);

// CLAP clips: `count` clips of clip_s seconds at evenly spaced positions (count=4: 20/40/60/80 %), mono at
// dst_rate, each exactly round(clip_s * dst_rate) samples, or shorter (whole track) if the track is shorter.
std::vector<std::vector<float>> extract_clips(const std::filesystem::path& p, int count, double clip_s, int dst_rate);

// Same, for any decoder: decode(start_s, len_s) returns that range (len_s <= 0: to the end) of a track of
// duration_s seconds. The foobar component plugs in its input API here.
using RangeDecoder = std::function<DecodedAudio(double start_s, double len_s)>;
std::vector<std::vector<float>> extract_clips(double duration_s, const RangeDecoder& decode, int count, double clip_s,
                                              int dst_rate);

}  // namespace clap
