#include <catch_amalgamated.hpp>

#include <chrono>
#include <cmath>
#include <random>

#include "index.h"
#include "vecmath.h"

using namespace clap;

std::vector<TrackRecord> random_library(size_t n, int k, int d, uint64_t seed);

std::vector<TrackRecord> random_library(size_t n, int k, int d, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> g;
    std::vector<float> common(static_cast<size_t>(d), 0.0f);
    for (auto& x : common) x = g(rng) * 2;  // shared offset, as real embeddings have (anisotropy)
    std::vector<TrackRecord> rows;
    for (size_t i = 0; i < n; ++i) {
        TrackRecord r;
        r.id = int64_t(i + 1);
        r.path = "F:/lib/a" + std::to_string(i % 37) + "/b" + std::to_string(i % 91) + "/" + std::to_string(i) + ".flac";
        r.artist = "Artist " + std::to_string(i % 37);
        r.album = "Album " + std::to_string(i % 91);
        r.title = "Title " + std::to_string(i);
        r.clips = k;
        r.dim = d;
        std::vector<float> base(static_cast<size_t>(d), 0.0f), v(static_cast<size_t>(k) * d, 0.0f);
        for (auto& x : base) x = g(rng);
        for (int c = 0; c < k; ++c) {
            for (int j = 0; j < d; ++j) v[size_t(c) * d + j] = common[j] + base[j] + 0.3f * g(rng);
            normalize(v.data() + size_t(c) * d, size_t(d));
        }
        r.vectors.resize(v.size());
        to_half(v.data(), r.vectors.data(), v.size());
        rows.push_back(std::move(r));
    }
    return rows;
}

TEST_CASE("fp16 round trip and dot products", "[index]") {
    std::vector<float> a(512), b(512);
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    for (size_t i = 0; i < 512; ++i) { a[i] = g(rng); b[i] = g(rng); }
    normalize(a.data(), 512);
    normalize(b.data(), 512);
    std::vector<half> h(512);
    to_half(a.data(), h.data(), 512);
    double exact = 0;
    for (size_t i = 0; i < 512; ++i) exact += double(a[i]) * b[i];
    CHECK(std::abs(dot(a.data(), b.data(), 512) - exact) < 1e-5);
    CHECK(std::abs(dot_f16(h.data(), b.data(), 512) - exact) < 2e-3);
}

TEST_CASE("index scores equal a double-precision brute force", "[index]") {
    auto rows = random_library(500, 4, 512, 7);
    VectorIndex ix;
    ix.build(rows);
    REQUIRE(ix.size() == 500);
    REQUIRE(ix.dim() == 512);

    // reference: mean of clips, centre on library mean, normalise
    const size_t n = 500, D = 512;
    std::vector<std::vector<double>> m(n, std::vector<double>(D));
    std::vector<double> mu(D, 0.0);
    std::vector<float> tmp(4 * D);
    for (size_t i = 0; i < n; ++i) {
        from_half(rows[i].vectors.data(), tmp.data(), tmp.size());
        double s = 0;
        for (size_t j = 0; j < D; ++j) {
            m[i][j] = tmp[j] + tmp[D + j] + tmp[2 * D + j] + tmp[3 * D + j];
            s += m[i][j] * m[i][j];
        }
        for (size_t j = 0; j < D; ++j) { m[i][j] /= std::sqrt(s); mu[j] += m[i][j] / n; }
    }
    for (auto& v : m) {
        double s = 0;
        for (size_t j = 0; j < D; ++j) { v[j] -= mu[j]; s += v[j] * v[j]; }
        for (auto& x : v) x /= std::sqrt(s);
    }
    auto q = ix.track_vector(42);
    std::vector<float> scores;
    ix.score_tracks(q.data(), scores);
    double maxerr = 0;
    for (size_t i = 0; i < n; ++i) {
        double ref = 0;
        for (size_t j = 0; j < D; ++j) ref += m[42][j] * m[i][j];
        maxerr = std::max(maxerr, std::abs(ref - scores[i]));
    }
    CHECK(maxerr < 5e-3);
    CHECK(std::max_element(scores.begin(), scores.end()) - scores.begin() == 42);

    // centring removes the shared offset: random tracks are now near-orthogonal
    double avg = 0;
    for (size_t i = 0; i < n; ++i) avg += scores[i];
    CHECK(std::abs(avg / n) < 0.05);
}

TEST_CASE("best-clip scoring takes the best matching clip", "[index]") {
    auto rows = random_library(50, 4, 64, 3);
    VectorIndex ix;
    ix.build(rows);
    std::vector<float> clip(64);
    from_half(rows[7].vectors.data() + 2 * 64, clip.data(), 64);  // clip 2 of track 7
    std::vector<float> s;
    ix.score_best_clip(clip.data(), s);
    CHECK(s[7] == Catch::Approx(1.0).margin(2e-3));
    CHECK(std::max_element(s.begin(), s.end()) - s.begin() == 7);
}

TEST_CASE("lookup and normalised keys", "[index]") {
    auto rows = random_library(20, 4, 64, 4);
    VectorIndex ix;
    ix.build(rows);
    CHECK(ix.find(rows[5].path) == 5);
    CHECK(ix.find("nope") == -1);
    CHECK(normalise_key("Björk") == normalise_key("BJORK"));
    CHECK(normalise_key("Jóga (Remastered 2022)") == normalise_key("joga"));
    CHECK(normalise_key("Song [Live]") == "song");
}

TEST_CASE("search over 25k tracks takes milliseconds", "[index][perf]") {
    auto rows = random_library(25000, 4, 512, 9);
    VectorIndex ix;
    ix.build(rows);
    auto q = ix.track_vector(0);
    std::vector<float> s;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; ++r) ix.score_tracks(q.data(), s);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10;
    auto t1 = std::chrono::steady_clock::now();
    ix.score_best_clip(q.data(), s);
    double ms_clip = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    WARN("25k tracks: mean-vector search " << ms << " ms, best-clip search " << ms_clip << " ms");
    CHECK(ms < 10);
    CHECK(ms_clip < 40);
}
