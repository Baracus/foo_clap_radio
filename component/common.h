#pragma once
// Shared helpers for the foobar2000 component: profile paths, UTF-8 conversion, logging.
#include <foobar2000/SDK/foobar2000.h>
#include <foobar2000/SDK/coreDarkMode.h>

#include <memory>

#include <filesystem>
#include <string>

namespace clapradio {

namespace fs = std::filesystem;

constexpr const char* kVersion = "1.0.0";
constexpr const wchar_t* kModelId = L"larger_clap_music_and_speech";

fs::path component_dir();  // folder of foo_clap_radio.dll
fs::path data_dir();       // <profile>\foo_clap_radio (created on demand)
fs::path model_dir();      // where the model is or will be downloaded to
bool model_present(const fs::path& dir);

std::string u8(const fs::path& p);
std::string u8(const std::wstring& w);
std::wstring wide(const std::string& u8);

// Console + <profile>\foo_clap_radio\foo_clap_radio.log. Thread-safe.
void log(const std::string& msg);
// Append one line to <profile>\foo_clap_radio\failed.log. Thread-safe.
void log_failed(const std::string& path, const std::string& error);

std::string format_duration(double seconds);  // "2 h 05 min", "4 min 10 s"

// WM_ERASEBKGND for our plain Win32 windows: paints the background with the brush foobar2000's dark mode hooks
// return for WM_CTLCOLORDLG (falls back to the system face colour), so the window follows the dark theme.
bool erase_themed(HWND wnd, HDC dc);

}  // namespace clapradio
