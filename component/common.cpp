#include "common.h"

#include <chrono>
#include <format>
#include <fstream>
#include <mutex>

#include "model_fetch.h"

namespace clapradio {

std::string u8(const std::wstring& w) { return pfc::stringcvt::string_utf8_from_wide(w.c_str()).get_ptr(); }
std::string u8(const fs::path& p) { return u8(p.wstring()); }
std::wstring wide(const std::string& s) { return pfc::stringcvt::string_wide_from_utf8(s.c_str()).get_ptr(); }

fs::path component_dir() {
    pfc::string8 native;
    filesystem::g_get_native_path(core_api::get_my_full_path(), native);
    return fs::path(wide(native.get_ptr())).parent_path();
}

fs::path data_dir() {
    static const fs::path dir = [] {
        pfc::string8 native;
        filesystem::g_get_native_path(core_api::get_profile_path(), native);
        const fs::path profile = fs::path(wide(native.get_ptr()));
        const fs::path p = profile / L"foo_clap_radio";
        std::error_code ec;
        // Up to 0.5.0 the component was called "Sonic radio": take over its data (database, model, logs).
        const fs::path old = profile / L"foo_sonic";
        if (!fs::exists(p, ec) && fs::is_directory(old, ec)) {
            fs::rename(old, p, ec);
            if (!ec) {
                for (const wchar_t* sfx : {L"", L"-wal", L"-shm"})
                    fs::rename(p / (std::wstring(L"sonic.db") + sfx), p / (std::wstring(L"clap_radio.db") + sfx), ec);
                fs::rename(p / L"foo_sonic.log", p / L"foo_clap_radio.log", ec);
            }
        }
        fs::create_directories(p, ec);
        return p;
    }();
    return dir;
}

bool model_present(const fs::path& dir) {
    for (const auto& f : model_files())
        if (!fs::exists(dir / f.name)) return false;
    return true;
}

fs::path model_dir() {
    // A copy next to the DLL (manual install) wins; otherwise the profile folder, where downloads go.
    const fs::path local = component_dir() / L"models" / kModelId;
    if (model_present(local)) return local;
    return data_dir() / L"models" / kModelId;
}

namespace {
std::mutex g_log_mu;
std::string stamp() {
    return std::format("{:%Y-%m-%d %H:%M:%S}",
                       std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
}
}  // namespace

void log(const std::string& msg) {
    console::print(("CLAP Radio: " + msg).c_str());
    std::lock_guard l(g_log_mu);
    const fs::path p = data_dir() / L"foo_clap_radio.log";
    static bool checked = false;
    if (!checked) {  // once per session: keep the log small by rotating it at 1 MB
        checked = true;
        std::error_code ec;
        if (fs::file_size(p, ec) > (1u << 20) && !ec) fs::rename(p, data_dir() / L"foo_clap_radio.old.log", ec);
    }
    std::ofstream f(p, std::ios::app | std::ios::binary);
    f << stamp() << " " << msg << "\n";
}

void log_failed(const std::string& path, const std::string& error) {
    std::lock_guard l(g_log_mu);
    std::ofstream f(data_dir() / L"failed.log", std::ios::app | std::ios::binary);
    f << stamp() << "\t" << path << "\t" << error << "\n";
}

bool erase_themed(HWND wnd, HDC dc) {
    HBRUSH br = HBRUSH(SendMessageW(wnd, WM_CTLCOLORDLG, WPARAM(dc), LPARAM(wnd)));
    if (!br) br = GetSysColorBrush(COLOR_BTNFACE);
    RECT rc{};
    GetClientRect(wnd, &rc);
    FillRect(dc, &rc, br);
    return true;
}

std::string format_duration(double s) {
    if (s < 0 || s > 1e7) return "?";
    const long long t = (long long)(s + 0.5);
    if (t >= 3600) return std::format("{} h {:02} min", t / 3600, (t % 3600) / 60);
    if (t >= 60) return std::format("{} min {:02} s", t / 60, t % 60);
    return std::format("{} s", t);
}

}  // namespace clapradio
