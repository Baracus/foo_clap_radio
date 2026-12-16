#pragma once
// Modeless "CLAP Radio: library analysis" window. Main thread only. Closing it does not stop the analysis.
namespace clapradio {
void show_progress_window();
void close_progress_window();
}  // namespace clapradio
