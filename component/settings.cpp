#include "settings.h"

#include <algorithm>

namespace clapradio::settings {

// {A1C3E5F7-0B2D-4F61-8A3C-5E7091B2D4F6} .. one GUID per variable, last byte varies
#define CLAP_GUID(n) {0xa1c3e5f7, 0x0b2d, 0x4f61, {0x8a, 0x3c, 0x5e, 0x70, 0x91, 0xb2, 0xd4, n}}

cfg_int length(CLAP_GUID(0x01), 50);
cfg_int lookahead(CLAP_GUID(0x02), 5);
cfg_int pool(CLAP_GUID(0x03), 200);
cfg_int artist_gap(CLAP_GUID(0x04), 10);
cfg_int album_gap(CLAP_GUID(0x05), 20);
cfg_int adventurousness(CLAP_GUID(0x06), 50);
cfg_int follow(CLAP_GUID(0x07), 30);
cfg_int gravity(CLAP_GUID(0x08), 20);
cfg_int skip_penalty(CLAP_GUID(0x09), 30);
cfg_int skip_seconds(CLAP_GUID(0x0a), 30);
cfg_string query_filter(CLAP_GUID(0x0b), "");

clap::PlaylistParams params() {
    clap::PlaylistParams p;
    p.length = int(std::clamp<int64_t>(length.get(), 1, 1000));
    p.pool = int(std::clamp<int64_t>(pool.get(), 10, 5000));
    p.artist_gap = int(std::clamp<int64_t>(artist_gap.get(), 0, 100));
    p.album_gap = int(std::clamp<int64_t>(album_gap.get(), 0, 200));
    p.adventurousness = std::clamp<int64_t>(adventurousness.get(), 0, 100) / 100.0;
    p.alpha = std::clamp<int64_t>(follow.get(), 0, 100) / 100.0;
    p.beta = std::clamp<int64_t>(gravity.get(), 0, 100) / 100.0;
    p.gamma = std::clamp<int64_t>(skip_penalty.get(), 0, 100) / 100.0;
    return p;
}

void reset() {
    length = 50;
    lookahead = 5;
    pool = 200;
    artist_gap = 10;
    album_gap = 20;
    adventurousness = 50;
    follow = 30;
    gravity = 20;
    skip_penalty = 30;
    skip_seconds = 30;
    query_filter = "";
}

}  // namespace clapradio::settings
