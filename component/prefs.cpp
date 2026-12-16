// Preferences > Tools > CLAP Radio: playlist and radio settings, plus analysis status.
#include "analyzer.h"
#include "common.h"
#include "settings.h"

#include <commctrl.h>

#include <algorithm>
#include <format>
#include <vector>

namespace clapradio {

namespace {

// {C2D7E4A9-5B13-4F6E-8D2A-9F0B1C3E5A72}
constexpr GUID guid_prefs = {0xc2d7e4a9, 0x5b13, 0x4f6e, {0x8d, 0x2a, 0x9f, 0x0b, 0x1c, 0x3e, 0x5a, 0x72}};

struct NumField {
    cfg_int* var;
    const wchar_t* label;
    const wchar_t* hint;
    int64_t def, lo, hi;
    HWND edit = nullptr;
};

class clap_prefs_instance : public preferences_page_instance {
public:
    clap_prefs_instance(HWND parent, preferences_page_callback::ptr cb) : cb_(cb) {
        fields_ = {
            {&settings::length, L"Playlist length", L"tracks", 50, 1, 1000},
            {&settings::artist_gap, L"Artist gap", L"tracks before an artist repeats", 10, 0, 100},
            {&settings::album_gap, L"Album gap", L"tracks before an album repeats", 20, 0, 200},
            {&settings::pool, L"Candidate pool", L"best matches to choose from", 200, 10, 5000},
            {&settings::lookahead, L"Radio look-ahead", L"tracks queued after the playing one", 5, 1, 50},
            {&settings::follow, L"Radio follows the music", L"% per track (0 = stays on the seed)", 30, 0, 100},
            {&settings::gravity, L"Pull back to the seed", L"%", 20, 0, 100},
            {&settings::skip_penalty, L"Skip penalty", L"% (how hard a skip steers away)", 30, 0, 100},
            {&settings::skip_seconds, L"Skip threshold", L"seconds (leaving a track earlier counts as a skip)", 30, 1,
             600},
        };
        static bool registered = false;
        if (!registered) {
            WNDCLASSEXW wc{sizeof(wc)};
            wc.lpfnWndProc = proc;
            wc.hInstance = core_api::get_my_instance();
            wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
            wc.hbrBackground = HBRUSH(COLOR_BTNFACE + 1);
            wc.lpszClassName = L"foo_clap_radio_prefs";
            RegisterClassExW(&wc);
            registered = true;
        }
        RECT rc{};
        GetClientRect(parent, &rc);
        wnd_ = CreateWindowExW(WS_EX_CONTROLPARENT, L"foo_clap_radio_prefs", L"", WS_CHILD, 0, 0, rc.right, rc.bottom,
                               parent, nullptr, core_api::get_my_instance(), this);
        font_ = HFONT(SendMessageW(parent, WM_GETFONT, 0, 0));
        build();
        dark_.AddDialogWithControls(wnd_);  // follow foobar2000's dark mode
        load_values(false);
        loading_ = false;
    }
    ~clap_prefs_instance() {
        if (wnd_ && IsWindow(wnd_)) DestroyWindow(wnd_);
    }

    t_uint32 get_state() override {
        // dark_mode_supported: without it foobar2000 switches the whole Preferences dialog to light while this page shows
        t_uint32 s = preferences_state::resettable | preferences_state::dark_mode_supported;
        if (changed()) s |= preferences_state::changed;
        return s;
    }
    fb2k::hwnd_t get_wnd() override { return wnd_; }
    void apply() override {
        for (auto& f : fields_) *f.var = std::clamp<int64_t>(read_num(f.edit, f.def), f.lo, f.hi);
        settings::adventurousness = int64_t(SendMessageW(adv_, TBM_GETPOS, 0, 0));
        settings::query_filter = read_text(filter_).c_str();
        load_values(false);  // show clamped values
        cb_->on_state_changed();
    }
    void reset() override {
        load_values(true);
        cb_->on_state_changed();
    }

private:
    static LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == WM_NCCREATE)
            SetWindowLongPtrW(h, GWLP_USERDATA, LONG_PTR(reinterpret_cast<CREATESTRUCTW*>(lp)->lpCreateParams));
        auto* self = reinterpret_cast<clap_prefs_instance*>(GetWindowLongPtrW(h, GWLP_USERDATA));
        if (self && !self->loading_) {
            if (msg == WM_COMMAND && HIWORD(wp) == EN_CHANGE) self->cb_->on_state_changed();
            if (msg == WM_HSCROLL) self->cb_->on_state_changed();
        }
        if (msg == WM_ERASEBKGND && erase_themed(h, HDC(wp))) return 1;
        if (msg == WM_DESTROY) SetWindowLongPtrW(h, GWLP_USERDATA, 0);
        return DefWindowProcW(h, msg, wp, lp);
    }

    HWND mk(const wchar_t* cls, const wchar_t* text, DWORD style, DWORD ex, int x, int y, int w, int hh) {
        HWND c = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, S(x), S(y), S(w), S(hh), wnd_, nullptr,
                                 core_api::get_my_instance(), nullptr);
        SendMessageW(c, WM_SETFONT, WPARAM(font_), FALSE);
        return c;
    }
    int S(int v) const { return MulDiv(v, dpi_, 96); }

    void build() {
        HDC dc = GetDC(nullptr);
        dpi_ = GetDeviceCaps(dc, LOGPIXELSY);
        ReleaseDC(nullptr, dc);
        int y = 4;
        mk(L"STATIC", L"Adventurousness", SS_LEFT, 0, 4, y + 4, 150, 18);
        mk(L"STATIC", L"familiar", SS_RIGHT, 0, 156, y + 4, 56, 18);
        adv_ = mk(TRACKBAR_CLASSW, L"", TBS_HORZ | TBS_NOTICKS | WS_TABSTOP, 0, 214, y, 170, 26);
        SendMessageW(adv_, TBM_SETRANGE, TRUE, MAKELPARAM(0, 100));
        mk(L"STATIC", L"adventurous", SS_LEFT, 0, 388, y + 4, 90, 18);
        y += 34;
        for (auto& f : fields_) {
            mk(L"STATIC", f.label, SS_LEFT, 0, 4, y + 3, 150, 18);
            f.edit = mk(L"EDIT", L"", ES_NUMBER | ES_RIGHT | WS_TABSTOP, WS_EX_CLIENTEDGE, 160, y, 52, 22);
            mk(L"STATIC", f.hint, SS_LEFT | SS_NOPREFIX, 0, 220, y + 3, 300, 18);
            y += 27;
        }
        y += 6;
        mk(L"STATIC", L"Only pick tracks matching this query (foobar2000 syntax, empty = whole library):",
           SS_LEFT | SS_NOPREFIX, 0, 4, y, 520, 18);
        y += 21;
        const int full = 456;  // fits the preferences page at any DPI (the page is ~465 dialog-scaled units wide)
        filter_ = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, 4, y, full, 22);
        SendMessageW(filter_, EM_SETCUEBANNER, TRUE, LPARAM(L"e.g. NOT GENRE HAS christmas   or   %length_seconds% LESS 600"));
        y += 34;
        const auto s = Analyzer::get().snapshot();
        auto ix = Analyzer::get().index();
        std::wstring status = std::format(L"Analysed: {} tracks ({} failed). In memory for playlists: {} tracks.",
                                          s.db_ok < 0 ? 0 : s.db_ok, s.db_failed < 0 ? 0 : s.db_failed,
                                          ix ? ix->ix.size() : 0);
        status += L"\r\nData folder: " + data_dir().wstring();
        mk(L"STATIC", status.c_str(), SS_LEFT | SS_NOPREFIX, 0, 4, y, full, 36);
    }

    void load_values(bool defaults) {
        const bool was = loading_;
        loading_ = true;
        for (auto& f : fields_)
            SetWindowTextW(f.edit, std::to_wstring(defaults ? f.def : f.var->get()).c_str());
        SendMessageW(adv_, TBM_SETPOS, TRUE, LPARAM(defaults ? 50 : settings::adventurousness.get()));
        SetWindowTextW(filter_, defaults ? L"" : wide(settings::query_filter.get().get_ptr()).c_str());
        loading_ = was;
    }

    static int64_t read_num(HWND e, int64_t def) {
        wchar_t buf[32] = {};
        GetWindowTextW(e, buf, 32);
        return buf[0] ? _wtoi64(buf) : def;
    }
    static std::string read_text(HWND e) {
        std::wstring w(size_t(GetWindowTextLengthW(e)) + 1, L'\0');
        w.resize(size_t(GetWindowTextW(e, w.data(), int(w.size()))));
        return u8(w);
    }
    bool changed() const {
        for (auto& f : fields_)
            if (read_num(f.edit, f.def) != f.var->get()) return true;
        if (int64_t(SendMessageW(adv_, TBM_GETPOS, 0, 0)) != settings::adventurousness.get()) return true;
        return read_text(filter_) != settings::query_filter.get().get_ptr();
    }

    preferences_page_callback::ptr cb_;
    HWND wnd_ = nullptr, adv_ = nullptr, filter_ = nullptr;
    HFONT font_ = nullptr;
    int dpi_ = 96;
    bool loading_ = true;
    std::vector<NumField> fields_;
    fb2k::CCoreDarkModeHooks dark_;
};

class clap_prefs : public preferences_page_v3 {
public:
    const char* get_name() override { return "CLAP Radio"; }
    GUID get_guid() override { return guid_prefs; }
    GUID get_parent_guid() override { return guid_tools; }
    bool get_help_url(pfc::string_base&) override { return false; }
    preferences_page_instance::ptr instantiate(fb2k::hwnd_t parent, preferences_page_callback::ptr cb) override {
        return fb2k::service_new<clap_prefs_instance>(parent, cb);
    }
};
preferences_page_factory_t<clap_prefs> g_prefs;

}  // namespace
}  // namespace clapradio
