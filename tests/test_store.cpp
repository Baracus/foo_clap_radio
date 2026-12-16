#include <catch_amalgamated.hpp>

#include <cstring>
#include <filesystem>
#include <random>

#include "store.h"
#include "vecmath.h"

using namespace clap;
namespace fs = std::filesystem;

namespace {
struct TempDb {
    fs::path p;
    TempDb() {
        p = fs::temp_directory_path() / ("clap-radio-test-" + std::to_string(std::random_device{}()) + ".db");
    }
    ~TempDb() {
        std::error_code ec;
        for (auto s : {"", "-wal", "-shm"}) fs::remove(fs::path(p.wstring() + std::wstring(s, s + strlen(s))), ec);
    }
};
TrackRecord rec(const std::string& path, float x) {
    TrackRecord r;
    r.path = path;
    r.size = 100;
    r.mtime = 200;
    r.duration = 180;
    r.artist = "Björk";
    r.album = "Homogenic";
    r.title = "Jóga";
    r.model_id = "m";
    r.frontend_version = 1;
    r.clips = 4;
    r.dim = 8;
    std::vector<float> v(32, x);
    r.vectors.resize(32);
    to_half(v.data(), r.vectors.data(), 32);
    return r;
}
}  // namespace

TEST_CASE("store round trip and change detection", "[store]") {
    TempDb t;
    {
        Store s(t.p);
        CHECK(s.needs_analysis("F:/a.flac", 0, 100, 200, "m", 1));
        s.begin();
        s.put(rec("F:/a.flac", 0.5f));
        s.put(rec("F:/Mús/ß.mp3", 0.25f));
        s.commit();
        CHECK_FALSE(s.needs_analysis("F:/a.flac", 0, 100, 200, "m", 1));
        CHECK(s.needs_analysis("F:/a.flac", 0, 101, 200, "m", 1));  // size changed
        CHECK(s.needs_analysis("F:/a.flac", 0, 100, 201, "m", 1));  // modified time changed
        CHECK(s.needs_analysis("F:/a.flac", 0, 100, 200, "other", 1));  // other model
        CHECK(s.needs_analysis("F:/a.flac", 0, 100, 200, "m", 2));      // new front end
        CHECK(s.needs_analysis("F:/a.flac", 1, 100, 200, "m", 1));      // other subsong
    }
    {
        Store s(t.p);  // reopen: data persisted
        auto rows = s.load("m", 1);
        REQUIRE(rows.size() == 2);
        CHECK(rows[1].path == "F:/Mús/ß.mp3");
        CHECK(rows[1].artist == "Björk");
        float v[32];
        from_half(rows[1].vectors.data(), v, 32);
        CHECK(v[7] == 0.25f);
        CHECK(s.load("other", 1).empty());
        s.put(rec("F:/a.flac", 0.75f));  // upsert, no duplicate
        CHECK(s.load("m", 1).size() == 2);
        s.remove("F:/a.flac", 0);
        CHECK(s.load("m", 1).size() == 1);
    }
}

TEST_CASE("failed tracks are recorded and not retried until the file changes", "[store]") {
    TempDb t;
    Store s(t.p);
    TrackRecord r = rec("F:/bad.mp3", 0);
    r.status = TrackRecord::Failed;
    r.error = "cannot open";
    r.vectors.clear();
    r.clips = r.dim = 0;
    s.put(r);
    CHECK(s.count(TrackRecord::Failed) == 1);
    CHECK(s.load("m", 1).empty());
    CHECK_FALSE(s.needs_analysis("F:/bad.mp3", 0, 100, 200, "m", 1));
    CHECK(s.needs_analysis("F:/bad.mp3", 0, 100, 999, "m", 1));
}
