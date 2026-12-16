#include "index.h"

#include <algorithm>
#include <cwctype>
#include <stdexcept>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace clap {

namespace {
std::string key_of(const std::string& path, int subsong) { return path + '\x1f' + std::to_string(subsong); }

std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}
std::string narrow(const std::wstring& w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
}  // namespace

std::string normalise_key(const std::string& utf8) {
    std::wstring w = widen(utf8), out;
    // fold case and strip accents (NFD, then drop combining marks)
    int n = FoldStringW(MAP_COMPOSITE, w.c_str(), int(w.size()), nullptr, 0);
    std::wstring d(size_t(std::max(n, 0)), L'\0');
    if (n > 0) FoldStringW(MAP_COMPOSITE, w.c_str(), int(w.size()), d.data(), n);
    int depth = 0;
    for (wchar_t c : d) {
        if (c == L'(' || c == L'[') { ++depth; continue; }
        if (c == L')' || c == L']') { depth = std::max(0, depth - 1); continue; }
        if (depth) continue;
        if (std::iswalnum(c)) out += wchar_t(std::towlower(c));
    }
    return narrow(out);
}

std::vector<float> mean_of_clips(const float* clips, int k, int dim) {
    std::vector<float> m(size_t(dim), 0.0f);
    for (int c = 0; c < k; ++c)
        for (int j = 0; j < dim; ++j) m[j] += clips[size_t(c) * dim + j];
    normalize(m.data(), m.size());
    return m;
}

void VectorIndex::build(const std::vector<TrackRecord>& rows) {
    info_.clear();
    track_.clear();
    clip_.clear();
    by_key_.clear();
    dim_ = clips_ = 0;
    for (auto& r : rows) {
        if (r.dim <= 0 || r.clips <= 0) continue;
        if (!dim_) { dim_ = r.dim; clips_ = r.clips; }
        if (r.dim == dim_ && r.clips == clips_) continue;
        throw std::runtime_error("mixed vector shapes in store");
    }
    if (!dim_) return;
    const size_t n = rows.size(), D = size_t(dim_), K = size_t(clips_);
    std::vector<float> means(n * D), tmp(K * D);
    mean_.assign(D, 0.0f);
    info_.reserve(n);
    clip_.resize(n * K * D);
    for (size_t i = 0; i < n; ++i) {
        auto& r = rows[i];
        from_half(r.vectors.data(), tmp.data(), K * D);
        auto m = mean_of_clips(tmp.data(), int(K), int(D));
        std::copy(m.begin(), m.end(), means.begin() + i * D);
        for (size_t j = 0; j < D; ++j) mean_[j] += m[j] / float(n);
        std::copy(r.vectors.begin(), r.vectors.end(), clip_.begin() + i * K * D);
        TrackInfo t;
        t.id = r.id;
        t.path = r.path;
        t.subsong = r.subsong;
        t.duration = r.duration;
        t.artist = r.artist;
        t.album = r.album;
        t.title = r.title;
        t.artist_key = normalise_key(r.artist);
        t.album_key = t.artist_key + '\x1f' + normalise_key(r.album);
        t.recording_key = t.artist_key + '\x1f' + normalise_key(r.title);
        by_key_.emplace(key_of(r.path, r.subsong), info_.size());
        info_.push_back(std::move(t));
    }
    track_.resize(n * D);
    std::vector<float> c(D);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < D; ++j) c[j] = means[i * D + j] - mean_[j];
        normalize(c.data(), D);
        to_half(c.data(), track_.data() + i * D, D);
    }
}

long VectorIndex::find(const std::string& path, int subsong) const {
    auto it = by_key_.find(key_of(path, subsong));
    return it == by_key_.end() ? -1 : long(it->second);
}

void VectorIndex::score_tracks(const float* q, std::vector<float>& out) const {
    out.resize(info_.size());
    const size_t D = size_t(dim_);
    for (size_t i = 0; i < info_.size(); ++i) out[i] = dot_f16(track_.data() + i * D, q, D);
}

void VectorIndex::score_best_clip(const float* q, std::vector<float>& out) const {
    out.resize(info_.size());
    const size_t D = size_t(dim_), K = size_t(clips_);
    for (size_t i = 0; i < info_.size(); ++i) {
        float best = -2.0f;
        for (size_t k = 0; k < K; ++k) best = std::max(best, dot_f16(clip_.data() + (i * K + k) * D, q, D));
        out[i] = best;
    }
}

std::vector<float> VectorIndex::track_vector(size_t i) const {
    std::vector<float> v(static_cast<size_t>(dim_), 0.0f);
    from_half(track_.data() + i * dim_, v.data(), v.size());
    return v;
}

std::vector<float> VectorIndex::centre(const std::vector<float>& v) const {
    std::vector<float> c(v.size());
    for (size_t j = 0; j < v.size(); ++j) c[j] = v[j] - (j < mean_.size() ? mean_[j] : 0.0f);
    normalize(c.data(), c.size());
    return c;
}

}  // namespace clap
