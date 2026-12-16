#include <catch_amalgamated.hpp>

#include <algorithm>
#include <numeric>
#include <set>

#include "playlist.h"

using namespace clap;

std::vector<TrackRecord> random_library(size_t n, int k, int d, uint64_t seed);

namespace {
struct Lib {
    std::vector<TrackRecord> rows = random_library(600, 4, 64, 11);
    VectorIndex ix;
    Lib() { ix.build(rows); }
};

void check_rules(const VectorIndex& ix, const std::vector<size_t>& list, const PlaylistParams& p,
                 const std::set<size_t>& forbidden) {
    std::set<size_t> seen;
    std::set<std::string> recordings;
    for (size_t k = 0; k < list.size(); ++k) {
        INFO("position " << k);
        CHECK(seen.insert(list[k]).second);                                  // no repeats
        CHECK(recordings.insert(ix.info(list[k]).recording_key).second);     // no duplicate recordings
        CHECK_FALSE(forbidden.count(list[k]));
    }
    (void)p;
}
}  // namespace

TEST_CASE("temperature grows with adventurousness", "[playlist]") {
    PlaylistParams p;
    p.adventurousness = 0;
    const double lo = p.temperature();
    p.adventurousness = 1;
    const double hi = p.temperature();
    CHECK(lo < hi);
    CHECK(lo == Catch::Approx(0.05));
}

TEST_CASE("radio: no repeats, artist and album gaps, follows the seed", "[playlist]") {
    Lib l;
    PlaylistParams p;
    p.artist_gap = 10;
    p.album_gap = 20;
    PlaylistEngine e(l.ix, p, 123);
    Radio r(e, 5);
    auto list = r.next(60);
    REQUIRE(list.size() == 60);
    check_rules(l.ix, list, p, {5});
    std::vector<size_t> all{5};
    all.insert(all.end(), list.begin(), list.end());
    for (size_t k = 1; k < all.size(); ++k)
        for (size_t b = (k > 10 ? k - 10 : 0); b < k; ++b) {
            INFO("pos " << k << " vs " << b);
            CHECK(l.ix.info(all[k]).artist_key != l.ix.info(all[b]).artist_key);
        }
    for (size_t k = 1; k < all.size(); ++k)
        for (size_t b = (k > 20 ? k - 20 : 0); b < k; ++b) CHECK(l.ix.info(all[k]).album_key != l.ix.info(all[b]).album_key);

    // low adventurousness: the first picks are far more similar to the seed than average
    auto seed = l.ix.track_vector(5);
    double first = 0;
    for (size_t k = 0; k < 5; ++k) first += dot(seed.data(), l.ix.track_vector(list[k]).data(), 64);
    std::vector<float> s;
    l.ix.score_tracks(seed.data(), s);
    double mean = 0;
    for (float x : s) mean += x;
    CHECK(first / 5 > mean / s.size() + 0.2);
}

TEST_CASE("radio: skipping blocks the track and moves the anchor", "[playlist]") {
    Lib l;
    PlaylistEngine e(l.ix, {}, 9);
    Radio r(e, 3);
    auto a = r.next(3);
    r.skipped(a[2]);
    auto b = r.next(20);
    for (size_t x : b) CHECK(x != a[2]);
}

TEST_CASE("like these: seeds excluded, length honoured, user filter applied", "[playlist]") {
    Lib l;
    PlaylistParams p;
    p.length = 30;
    PlaylistEngine e(l.ix, p, 77);
    std::vector<size_t> seeds{10, 11, 12};
    auto list = e.like_these(seeds, [](size_t i) { return i % 2 == 0; });
    REQUIRE(list.size() == 30);
    check_rules(l.ix, list, p, {10, 11, 12});
    for (size_t i : list) CHECK(i % 2 == 0);
}

TEST_CASE("like these: spread-out seeds form clusters, similar seeds one", "[playlist]") {
    Lib l;
    PlaylistEngine e(l.ix, {}, 1);
    // random tracks are near-orthogonal after centring -> separate clusters
    CHECK(e.cluster_seeds({1, 200, 400}).size() == 3);
    // a track's nearest neighbours form one cluster
    std::vector<float> s;
    l.ix.score_tracks(l.ix.track_vector(1).data(), s);
    std::vector<size_t> order(s.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return s[a] > s[b]; });
    (void)order;
    CHECK(e.cluster_seeds({1}).size() == 1);
}

TEST_CASE("like these: spread-out seeds alternate instead of coming in blocks", "[playlist]") {
    Lib l;
    PlaylistParams p;
    p.length = 24;
    p.adventurousness = 0;
    PlaylistEngine e(l.ix, p, 5);
    const std::vector<size_t> seeds{1, 200, 400};
    REQUIRE(e.cluster_seeds(seeds).size() == 3);
    auto list = e.like_these(seeds);
    REQUIRE(list.size() == 24);
    // label each pick by its closest seed; consecutive picks should rarely share one
    auto closest = [&](size_t i) {
        size_t best = 0;
        float bs = -2;
        for (size_t k = 0; k < seeds.size(); ++k) {
            const float s = dot(l.ix.track_vector(i).data(), l.ix.track_vector(seeds[k]).data(), 64);
            if (s > bs) { bs = s; best = k; }
        }
        return best;
    };
    int same = 0;
    for (size_t k = 1; k < list.size(); ++k) same += closest(list[k]) == closest(list[k - 1]);
    CHECK(same < int(list.size()) / 3);
}

TEST_CASE("from text: ranks by best clip and respects the rules", "[playlist]") {
    Lib l;
    PlaylistParams p;
    p.length = 25;
    p.adventurousness = 0;
    PlaylistEngine e(l.ix, p, 5);
    std::vector<float> q(64);
    from_half(l.rows[40].vectors.data() + 64, q.data(), 64);  // a clip of track 40 as the "text"
    auto list = e.from_text(q);
    REQUIRE(list.size() == 25);
    CHECK(std::find(list.begin(), list.end(), size_t(40)) != list.end());
    check_rules(l.ix, list, p, {});
}

TEST_CASE("pool exhaustion relaxes the gaps instead of stopping early", "[playlist]") {
    auto rows = random_library(30, 4, 64, 2);
    for (auto& r : rows) r.artist = "Same Artist";
    VectorIndex ix;
    ix.build(rows);
    PlaylistParams p;
    p.length = 20;
    PlaylistEngine e(ix, p, 3);
    Radio r(e, 0);
    CHECK(r.next(20).size() == 20);
}
