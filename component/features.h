#pragma once
// Playlist features: CLAP Radio, "Playlist like these", "Playlist from description". Main thread only.
#include "common.h"

namespace clapradio::features {

void start_radio(metadb_handle_list_cref selection);
void stop_radio();
bool radio_active();
void like_these(metadb_handle_list_cref selection);
void show_prompt_dialog();
void shutdown();  // initquit::on_quit

}  // namespace clapradio::features
