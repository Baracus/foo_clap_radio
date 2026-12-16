#include "progress_window.h"

#include "analyzer.h"

#include <commctrl.h>

#include <format>

#pragma comment(lib, "comctl32.lib")

namespace clapradio {

namespace {

constexpr wchar_t kClass[] = L"foo_clap_radio_progress";
enum { IdPause = 101, IdCancel, IdClose, IdTimer = 1 };

HWND g_wnd = nullptr;
std::unique_ptr<fb2k::CCoreDarkModeHooks> g_dark;
HFONT g_font = nullptr;
UINT screen_dpi() {  // the SDK targets Windows 7, so no per-monitor DPI API
    HDC dc = GetDC(nullptr);
    const int d = GetDeviceCaps(dc, LOGPIXELSY);
    ReleaseDC(nullptr, dc);
    return d > 0 ? UINT(d) : 96;
}

HWND g_phase, g_bar, g_detail, g_file, g_pause, g_cancel, g_close;

std::wstring phase_text(const ProgressSnapshot& s) {
    switch (s.phase) {
        case Phase::Idle: return L"Idle";
        case Phase::Checking: return wide(s.message);
        case Phase::Downloading:
            return std::format(L"Downloading the model files: {:.0f} of {:.0f} MB{}", s.dl_done / 1048576.0,
                               s.dl_total / 1048576.0, s.paused ? L" (paused)" : L"");
        case Phase::LoadingModel: return L"Starting the model on the GPU...";
        case Phase::Analysing:
            return std::format(L"Analysing: {} of {} tracks{}", s.done, s.total, s.paused ? L" (paused)" : L"");
        case Phase::Done: return L"Finished";
        case Phase::Cancelled: return L"Cancelled";
        case Phase::Error: return L"Stopped by an error";
    }
    return L"";
}

void update() {
    if (!g_wnd) return;
    const auto s = Analyzer::get().snapshot();
    SetWindowTextW(g_phase, phase_text(s).c_str());

    int pos = 0;
    if (s.phase == Phase::Downloading && s.dl_total) pos = int(1000.0 * s.dl_done / s.dl_total);
    if (s.phase == Phase::Analysing && s.total) pos = int(1000.0 * s.done / s.total);
    if (s.phase == Phase::Done) pos = 1000;
    SendMessageW(g_bar, PBM_SETPOS, pos, 0);
    SendMessageW(g_bar, PBM_SETSTATE, s.paused ? PBST_PAUSED : (s.phase == Phase::Error ? PBST_ERROR : PBST_NORMAL), 0);

    std::wstring detail;
    if (s.phase == Phase::Analysing) {
        const double left = s.rate > 0 ? (s.total - s.done) / s.rate : -1;
        detail = std::format(L"{:.1f} tracks/s on {}   ·   elapsed {}   ·   about {} left   ·   {} failed", s.rate,
                             wide(s.provider), wide(format_duration(s.elapsed_s)), wide(format_duration(left)),
                             s.failed);
    } else if (s.phase == Phase::Done || s.phase == Phase::Cancelled || s.phase == Phase::Error) {
        detail = wide(s.message);
    } else if (s.phase == Phase::Downloading) {
        detail = L"One-time download from Hugging Face into the foobar2000 profile folder. Safe to cancel: it resumes.";
    }
    if (s.db_ok >= 0)
        detail += std::format(L"{}Database: {} tracks analysed, {} failed", detail.empty() ? L"" : L"\r\n", s.db_ok,
                              s.db_failed);
    SetWindowTextW(g_detail, detail.c_str());
    SetWindowTextW(g_file, s.phase == Phase::Analysing ? wide(s.current).c_str() : L"");

    const bool active = Analyzer::get().busy();
    EnableWindow(g_pause, active && (s.phase == Phase::Analysing || s.phase == Phase::Downloading));
    EnableWindow(g_cancel, active);
    SetWindowTextW(g_pause, s.paused ? L"Resume" : L"Pause");
}

LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            auto mk = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int hgt, int id) {
                HWND c = CreateWindowExW(0, cls, text, WS_CHILD | WS_VISIBLE | style, x, y, w, hgt, h,
                                         HMENU(INT_PTR(id)), core_api::get_my_instance(), nullptr);
                SendMessageW(c, WM_SETFONT, WPARAM(g_font), TRUE);
                return c;
            };
            const UINT dpi = screen_dpi();
            auto S = [&](int v) { return MulDiv(v, dpi, 96); };
            g_phase = mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX, S(12), S(12), S(536), S(18), 0);
            g_bar = mk(PROGRESS_CLASSW, L"", 0, S(12), S(36), S(536), S(18), 0);
            SendMessageW(g_bar, PBM_SETRANGE32, 0, 1000);
            g_detail = mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX, S(12), S(62), S(536), S(36), 0);
            g_file = mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX | SS_PATHELLIPSIS, S(12), S(102), S(536), S(18), 0);
            g_pause = mk(L"BUTTON", L"Pause", BS_PUSHBUTTON | WS_TABSTOP, S(296), S(132), S(80), S(26), IdPause);
            g_cancel = mk(L"BUTTON", L"Cancel", BS_PUSHBUTTON | WS_TABSTOP, S(382), S(132), S(80), S(26), IdCancel);
            g_close = mk(L"BUTTON", L"Close", BS_DEFPUSHBUTTON | WS_TABSTOP, S(468), S(132), S(80), S(26), IdClose);
            SetTimer(h, IdTimer, 250, nullptr);
            return 0;
        }
        case WM_TIMER: update(); return 0;
        case WM_COMMAND:
            switch (LOWORD(wp)) {
                case IdPause: Analyzer::get().set_paused(!Analyzer::get().paused()); update(); return 0;
                case IdCancel: Analyzer::get().cancel(); update(); return 0;
                case IdClose:
                case IDCANCEL: DestroyWindow(h); return 0;
            }
            break;
        case WM_ERASEBKGND:
            if (erase_themed(h, HDC(wp))) return 1;
            break;
        case WM_CLOSE: DestroyWindow(h); return 0;
        case WM_DESTROY:
            KillTimer(h, IdTimer);
            modeless_dialog_manager::g_remove(h);
            g_wnd = nullptr;
            return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

}  // namespace

void show_progress_window() {
    if (g_wnd) {
        ShowWindow(g_wnd, SW_SHOWNORMAL);
        SetForegroundWindow(g_wnd);
        return;
    }
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{sizeof(wc)};
        wc.lpfnWndProc = proc;
        wc.hInstance = core_api::get_my_instance();
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = HBRUSH(COLOR_BTNFACE + 1);
        wc.lpszClassName = kClass;
        RegisterClassExW(&wc);
        registered = true;
        NONCLIENTMETRICSW ncm{sizeof(ncm)};
        SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(ncm), &ncm, 0);
        g_font = CreateFontIndirectW(&ncm.lfMessageFont);
    }
    HWND owner = core_api::get_main_window();
    const UINT dpi = screen_dpi();
    RECT rc{0, 0, MulDiv(560, dpi, 96), MulDiv(170, dpi, 96)};
    const DWORD style = WS_POPUP | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRectEx(&rc, style, FALSE, WS_EX_DLGMODALFRAME);
    RECT o{};
    GetWindowRect(owner, &o);
    const int w = rc.right - rc.left, hgt = rc.bottom - rc.top;
    g_wnd = CreateWindowExW(WS_EX_DLGMODALFRAME | WS_EX_CONTROLPARENT, kClass, L"CLAP Radio: library analysis", style,
                            o.left + ((o.right - o.left) - w) / 2, o.top + ((o.bottom - o.top) - hgt) / 2, w, hgt,
                            owner, nullptr, core_api::get_my_instance(), nullptr);
    if (!g_wnd) return;
    modeless_dialog_manager::g_add(g_wnd);
    g_dark = std::make_unique<fb2k::CCoreDarkModeHooks>();
    g_dark->AddDialogWithControls(g_wnd);
    update();
    ShowWindow(g_wnd, SW_SHOWNORMAL);
}

void close_progress_window() {
    if (g_wnd) DestroyWindow(g_wnd);
}

}  // namespace clapradio
