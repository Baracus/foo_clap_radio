#pragma once
// In-RAM vector index: brute-force dot products over fp16 vectors (AVX2 + F16C).
//  - track vectors: normalised mean of the clip vectors, then centred on the library mean and re-normalised
//    (used for track-to-track similarity: radio, "like these")
//  - clip vectors: un-centred, for text prompts (best-clip score)
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "store.h"
#include "vecmath.h"

namespace clap {

struct TrackInfo {
    int64_t id = 0;
    std::string path;
    int subsong = 0;
    double duration = 0;
    std::string artist, album, title;
    std::string artist_key, album_key, recording_key;  // normalised for the filters
};

std::string normalise_key(const std::string& utf8);  // lower case, letters and digits only, (...) and [...] removed

class VectorIndex {
public:
    void build(const std::vector<TrackRecord>& rows);

    size_t size() const { return info_.size(); }
    int dim() const { return dim_; }
    int clips() const { return clips_; }
    const TrackInfo& info(size_t i) const { return info_[i]; }
    long find(const std::string& path, int subsong = 0) const;  // -1 if absent

    // query must be L2-normalised and already centred (see centre())
    void score_tracks(const float* query, std::vector<float>& out) const;
    // query: L2-normalised text embedding; score = max over the track's clips
    void score_best_clip(const float* query, std::vector<float>& out) const;

    std::vector<float> track_vector(size_t i) const;            // centred, normalised
    std::vector<float> centre(const std::vector<float>& v) const;  // normalise(v - mean), v normalised mean-of-clips
    const std::vector<float>& library_mean() const { return mean_; }

private:
    int dim_ = 0, clips_ = 0;
    std::vector<TrackInfo> info_;
    std::vector<half> track_;  // [n][dim]
    std::vector<half> clip_;   // [n][clips][dim]
    std::vector<float> mean_;
    std::unordered_map<std::string, size_t> by_key_;
};

// mean of clip vectors (each normalised), normalised: the per-track vector before centring
std::vector<float> mean_of_clips(const float* clips, int k, int dim);

}  // namespace clap
