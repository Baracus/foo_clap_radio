#pragma once
// User settings (foobar2000 config variables) for the playlist features. Main thread.
#include "common.h"
#include "playlist.h"

namespace clapradio::settings {

extern cfg_int length;           // playlist length (tracks)
extern cfg_int lookahead;        // radio: tracks queued after the playing one
extern cfg_int pool;             // candidate pool
extern cfg_int artist_gap;       // tracks
extern cfg_int album_gap;        // tracks
extern cfg_int adventurousness;  // 0..100
extern cfg_int follow;           // radio anchor follow rate alpha, percent
extern cfg_int gravity;          // radio seed gravity beta, percent
extern cfg_int skip_penalty;     // radio skip penalty gamma, percent
extern cfg_int skip_seconds;     // a track left within this many seconds counts as skipped
extern cfg_string query_filter;  // foobar query; empty = whole library

clap::PlaylistParams params();
void reset();

}  // namespace clapradio::settings
