#include "features.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <memory>
#include <thread>
#include <unordered_map>

#include "analyzer.h"
#include "model.h"
#include "model_fetch.h"
#include "settings.h"

namespace clapradio::features {

namespace {

constexpr const char* kRadioPlaylist = "CLAP Radio";

void info_popup(const std::string& msg) { popup_message::g_show(msg.c_str(), "CLAP Radio"); }

std::shared_ptr<const IndexSnapshot> need_index() {
    auto snap = Analyzer::get().index();
    if (!snap || snap->ix.size() < 2) {
        info_popup(Analyzer::get().busy()
                       ? "The library analysis is still starting. Try again in a moment."
                       : "No analysed tracks yet. Run Library > CLAP Radio > Analyse library first.");
        return nullptr;
    }
    return snap;
}

std::vector<size_t> to_indices(const IndexSnapshot& s, metadb_handle_list_cref sel, size_t* missing = nullptr) {
    std::vector<size_t> out;
    size_t miss = 0;
    for (size_t i = 0; i < sel.get_count(); ++i) {
        const long k = s.ix.find(sel[i]->get_path(), int(sel[i]->get_subsong_index()));
        if (k >= 0)
            out.push_back(size_t(k));
        else
            ++miss;
    }
    if (missing) *missing = miss;
    return out;
}

// The user's query filter as a per-track mask. Returns false (after telling the user) if the query is invalid.
bool make_filter(const IndexSnapshot& s, clap::TrackFilter& out) {
    const pfc::string8 q = settings::query_filter.get();
    if (q.is_empty()) {
        out = {};
        return true;
    }
    search_filter::ptr f;
    try {
        f = search_filter_manager::get()->create(q.get_ptr());
    } catch (const std::exception& e) {
        info_popup(std::string("The query filter in Preferences > Tools > CLAP Radio is not valid:\n") + q.get_ptr() +
                   "\n\n" + e.what());
        return false;
    }
    metadb_handle_list list;
    list.prealloc(s.handles.size());
    for (auto& h : s.handles) list.add_item(h);
    auto mask = std::make_shared<std::vector<bool>>(s.handles.size());
    pfc::array_t<bool> res;
    res.set_size(s.handles.size());
    f->test_multi(list, res.get_ptr());
    size_t pass = 0;
    for (size_t i = 0; i < s.handles.size(); ++i) pass += ((*mask)[i] = res[i]);
    if (pass == 0) {
        info_popup(std::string("No analysed track matches the query filter: ") + q.get_ptr());
        return false;
    }
    out = [mask](size_t i) { return (*mask)[i]; };
    return true;
}

metadb_handle_list to_handles(const IndexSnapshot& s, const std::vector<size_t>& ids) {
    metadb_handle_list out;
    for (size_t i : ids) out.add_item(s.handles[i]);
    return out;
}

size_t find_playlist(const char* name) {
    auto pm = playlist_manager::get();
    pfc::string8 n;
    for (size_t i = 0, c = pm->get_playlist_count(); i < c; ++i)
        if (pm->playlist_get_name(i, n) && n == name) return i;
    return SIZE_MAX;
}

// New playlist (never touches the user's other playlists), activated but not played.
void new_playlist(const std::string& name, metadb_handle_list_cref items) {
    auto pm = playlist_manager::get();
    const size_t pl = pm->create_playlist(name.c_str(), SIZE_MAX, SIZE_MAX);
    pm->playlist_add_items(pl, items, pfc::bit_array_false());
    pm->set_active_playlist(pl);
}

std::string track_label(const IndexSnapshot& s, size_t i) {
    const auto& t = s.ix.info(i);
    if (!t.artist.empty() && !t.title.empty()) return t.artist + " - " + t.title;
    pfc::string8 name = pfc::string_filename(t.path.c_str());
    return name.get_ptr();
}

// ------------------------------------------------------------------------------------------------ radio

struct RadioSession {
    std::shared_ptr<const IndexSnapshot> snap;
    std::unique_ptr<clap::PlaylistEngine> engine;
    std::unique_ptr<clap::Radio> radio;
    std::unordered_map<const metadb_handle*, size_t> ids;  // tracks the radio put in its playlist
    metadb_handle_ptr current;
    double current_time = 0;
    bool active = false;
};
RadioSession g_radio;

void radio_append(size_t pl, int n) {
    if (n <= 0) return;
    auto picks = g_radio.radio->next(n);
    for (size_t i : picks) g_radio.ids[g_radio.snap->handles[i].get_ptr()] = i;
    playlist_manager::get()->playlist_add_items(pl, to_handles(*g_radio.snap, picks), pfc::bit_array_false());
}

// Keep `lookahead` tracks after the playing one; after a skip, replace what was queued with fresh picks.
void radio_top_up(bool replace_queued) {
    auto pm = playlist_manager::get();
    const size_t pl = find_playlist(kRadioPlaylist);
    size_t ppl = SIZE_MAX, pos = SIZE_MAX;
    if (pl == SIZE_MAX) return;
    if (!pm->get_playing_item_location(&ppl, &pos) || ppl != pl) {
        // right after a track change the location can lag; fall back to finding the playing track
        if (!g_radio.current.is_valid() || !pm->playlist_find_item(pl, g_radio.current, pos)) {
            log("radio: the playing track is not in the CLAP Radio playlist; not topping up");
            return;
        }
    }
    size_t count = pm->playlist_get_item_count(pl);
    if (replace_queued && count > pos + 1) {
        pm->playlist_remove_items(pl, pfc::bit_array_range(pos + 1, count - pos - 1));
        count = pos + 1;
    }
    const int want = int(std::clamp<int64_t>(settings::lookahead.get(), 1, 50));
    const size_t before = count - pos - 1;
    radio_append(pl, want - int(before));
    log(std::format("radio: playing #{}, {} queued before, {} after top-up{}", pos + 1, before,
                    pm->playlist_get_item_count(pl) - pos - 1, replace_queued ? " (replaced after skip)" : ""));
}

class radio_play_callback : public play_callback_static {
public:
    unsigned get_flags() override { return flag_on_playback_new_track | flag_on_playback_time; }
    void on_playback_new_track(metadb_handle_ptr track) override {
        if (!g_radio.active) return;
        bool skipped = false;
        if (g_radio.current.is_valid() && g_radio.current != track) {
            auto it = g_radio.ids.find(g_radio.current.get_ptr());
            const double len = g_radio.current->get_length();
            const double limit = double(settings::skip_seconds.get());
            if (it != g_radio.ids.end() && g_radio.current_time < limit && len > limit + 5) {
                g_radio.radio->skipped(it->second);
                skipped = true;
                log("radio: skip after " + std::to_string(int(g_radio.current_time)) + " s, steering away from " +
                    track_label(*g_radio.snap, it->second));
            }
        }
        g_radio.current = track;
        g_radio.current_time = 0;
        fb2k::inMainThread([skipped] {
            if (g_radio.active) radio_top_up(skipped);
        });
    }
    void on_playback_time(double t) override { g_radio.current_time = t; }
    void on_playback_starting(play_control::t_track_command, bool) override {}
    void on_playback_stop(play_control::t_stop_reason) override {}
    void on_playback_seek(double) override {}
    void on_playback_pause(bool) override {}
    void on_playback_edited(metadb_handle_ptr) override {}
    void on_playback_dynamic_info(const file_info&) override {}
    void on_playback_dynamic_info_track(const file_info&) override {}
    void on_volume_change(float) override {}
};
play_callback_static_factory_t<radio_play_callback> g_radio_cb;

// ------------------------------------------------------------------------------------------------ prompt dialog

std::unique_ptr<clap::ClapTextModel> g_text;  // created on the prompt thread on first use
std::thread g_prompt_thread;
std::atomic<bool> g_prompt_busy{false};
bool g_quitting = false;
HWND g_dlg = nullptr, g_edit, g_len, g_status, g_ok;
HFONT g_font = nullptr;
std::unique_ptr<fb2k::CCoreDarkModeHooks> g_prompt_dark;
enum { IdOk = 201, IdCancelBtn };

void finish_prompt(const std::string& text, std::vector<float> emb, const std::string& error) {
    // main thread
    if (g_quitting) return;
    g_prompt_busy = false;
    if (g_prompt_thread.joinable()) g_prompt_thread.join();
    if (!g_dlg) g_text.reset();  // dialog closed while the text was being embedded: free the ~500 MB text model
    if (g_dlg) {
        EnableWindow(g_ok, TRUE);
        EnableWindow(g_edit, TRUE);
    }
    if (!error.empty()) {
        if (g_dlg) SetWindowTextW(g_status, wide("Failed: " + error).c_str());
        log("prompt failed: " + error);
        return;
    }
    auto snap = need_index();
    if (!snap) return;
    clap::TrackFilter filter;
    if (!make_filter(*snap, filter)) return;
    auto p = settings::params();
    if (g_dlg) {
        wchar_t buf[16] = {};
        GetWindowTextW(g_len, buf, 16);
        const int n = _wtoi(buf);
        if (n > 0) p.length = std::min(n, 1000);
    }
    clap::PlaylistEngine engine(snap->ix, p);
    auto picks = engine.from_text(emb, filter);
    if (picks.empty()) {
        if (g_dlg) SetWindowTextW(g_status, L"No tracks found.");
        return;
    }
    new_playlist("CLAP: " + text, to_handles(*snap, picks));
    log(std::format("playlist from description \"{}\": {} tracks", text, picks.size()));
    if (g_dlg) DestroyWindow(g_dlg);
}

void run_prompt(std::string text) {
    std::vector<float> emb;
    std::string error;
    try {
        if (!g_text) {
            const fs::path dir = model_dir();
            if (!model_present(dir)) throw std::runtime_error("the model is not downloaded yet; run Analyse library first");
            const int threads = std::clamp(int(std::thread::hardware_concurrency()) / 2, 1, 8);
            g_text = std::make_unique<clap::ClapTextModel>(ort_env(), dir, threads);
        }
        emb = g_text->embed(text);
    } catch (const std::exception& e) {
        error = e.what();
    }
    fb2k::inMainThread([text, emb = std::move(emb), error] { finish_prompt(text, emb, error); });
}

void start_prompt() {
    if (g_prompt_busy) return;
    std::wstring w(1024, L'\0');
    w.resize(size_t(GetWindowTextW(g_edit, w.data(), int(w.size()))));
    std::string text = u8(w);
    while (!text.empty() && isspace((unsigned char)text.back())) text.pop_back();
    while (!text.empty() && isspace((unsigned char)text.front())) text.erase(text.begin());
    if (text.empty()) return;
    if (!need_index()) return;
    g_prompt_busy = true;
    EnableWindow(g_ok, FALSE);
    EnableWindow(g_edit, FALSE);
    SetWindowTextW(g_status, g_text ? L"Finding matching tracks..." : L"Loading the text model (a few seconds)...");
    if (g_prompt_thread.joinable()) g_prompt_thread.join();
    g_prompt_thread = std::thread(run_prompt, text);
}

LRESULT CALLBACK prompt_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CREATE: {
            HDC dc = GetDC(nullptr);
            const int dpi = GetDeviceCaps(dc, LOGPIXELSY);
            ReleaseDC(nullptr, dc);
            auto S = [&](int v) { return MulDiv(v, dpi, 96); };
            auto mk = [&](const wchar_t* cls, const wchar_t* text, DWORD style, DWORD ex, int x, int y, int w, int hh,
                          int id) {
                HWND c = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, S(x), S(y), S(w), S(hh), h,
                                         HMENU(INT_PTR(id)), core_api::get_my_instance(), nullptr);
                SendMessageW(c, WM_SETFONT, WPARAM(g_font), TRUE);
                return c;
            };
            mk(L"STATIC", L"Describe the music, for example \"calm solo piano\" or \"dark ambient drone\":", SS_LEFT, 0,
               12, 12, 456, 18, 0);
            g_edit = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, 12, 34, 456, 24, 0);
            mk(L"STATIC", L"Tracks:", SS_LEFT, 0, 12, 72, 50, 18, 0);
            g_len = mk(L"EDIT", std::to_wstring(settings::length.get()).c_str(), ES_NUMBER | WS_TABSTOP,
                       WS_EX_CLIENTEDGE, 62, 68, 50, 24, 0);
            g_status = mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX, 0, 12, 102, 456, 18, 0);
            g_ok = mk(L"BUTTON", L"Create playlist", BS_DEFPUSHBUTTON | WS_TABSTOP, 0, 268, 128, 110, 28, IdOk);
            mk(L"BUTTON", L"Close", BS_PUSHBUTTON | WS_TABSTOP, 0, 388, 128, 80, 28, IdCancelBtn);
            SendMessageW(g_edit, EM_SETCUEBANNER, TRUE, LPARAM(L"calm solo piano"));
            return 0;
        }
        case WM_COMMAND:
            if (LOWORD(wp) == IdOk || LOWORD(wp) == IDOK) {
                start_prompt();
                return 0;
            }
            if (LOWORD(wp) == IdCancelBtn || LOWORD(wp) == IDCANCEL) {
                DestroyWindow(h);
                return 0;
            }
            break;
        case WM_ERASEBKGND:
            if (erase_themed(h, HDC(wp))) return 1;
            break;
        case WM_CLOSE: DestroyWindow(h); return 0;
        case WM_DESTROY:
            modeless_dialog_manager::g_remove(h);
            g_dlg = nullptr;
            if (!g_prompt_busy) g_text.reset();  // the text model holds ~500 MB; reload it next time (a few seconds)
            return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ public

void start_radio(metadb_handle_list_cref sel) {
    if (sel.get_count() == 0) return;
    auto snap = need_index();
    if (!snap) return;
    auto seeds = to_indices(*snap, sel);
    if (seeds.empty()) {
        info_popup("This track has not been analysed yet. Use Analyse selected tracks first, or wait for the "
                   "library analysis.");
        return;
    }
    clap::TrackFilter filter;
    if (!make_filter(*snap, filter)) return;

    g_radio = RadioSession{};
    g_radio.snap = snap;
    g_radio.engine = std::make_unique<clap::PlaylistEngine>(snap->ix, settings::params());
    g_radio.radio = std::make_unique<clap::Radio>(*g_radio.engine, seeds[0], filter);
    g_radio.active = true;

    auto pm = playlist_manager::get();
    size_t pl = find_playlist(kRadioPlaylist);
    if (pl == SIZE_MAX)
        pl = pm->create_playlist(kRadioPlaylist, SIZE_MAX, SIZE_MAX);
    else
        pm->playlist_clear(pl);
    metadb_handle_list first;
    first.add_item(snap->handles[seeds[0]]);
    g_radio.ids[snap->handles[seeds[0]].get_ptr()] = seeds[0];
    pm->playlist_add_items(pl, first, pfc::bit_array_false());
    radio_append(pl, int(std::clamp<int64_t>(settings::lookahead.get(), 1, 50)));
    pm->set_active_playlist(pl);
    pm->set_playing_playlist(pl);
    pm->playlist_execute_default_action(pl, 0);
    log("radio started from " + track_label(*snap, seeds[0]));
}

void stop_radio() {
    if (!g_radio.active) return;
    g_radio = RadioSession{};
    log("radio stopped");
}

bool radio_active() { return g_radio.active; }

void like_these(metadb_handle_list_cref sel) {
    if (sel.get_count() == 0) return;
    auto snap = need_index();
    if (!snap) return;
    size_t missing = 0;
    auto seeds = to_indices(*snap, sel, &missing);
    if (seeds.empty()) {
        info_popup("None of the selected tracks has been analysed yet.");
        return;
    }
    clap::TrackFilter filter;
    if (!make_filter(*snap, filter)) return;
    clap::PlaylistEngine engine(snap->ix, settings::params());
    const size_t clusters = engine.cluster_seeds(seeds).size();
    auto picks = engine.like_these(seeds, filter);
    if (picks.empty()) {
        info_popup("No matching tracks found (check the query filter).");
        return;
    }
    std::string name = "Like " + track_label(*snap, seeds[0]);
    if (seeds.size() > 1) name += std::format(" and {} more", seeds.size() - 1);
    new_playlist(name, to_handles(*snap, picks));
    log(std::format("playlist like {} seed track(s) ({} cluster(s), {} not analysed): {} tracks", seeds.size(),
                    clusters, missing, picks.size()));
}

void show_prompt_dialog() {
    if (g_dlg) {
        ShowWindow(g_dlg, SW_SHOWNORMAL);
        SetForegroundWindow(g_dlg);
        return;
    }
    static bool registered = false;
    if (!registered) {
        WNDCLASSEXW wc{sizeof(wc)};
        wc.lpfnWndProc = prompt_proc;
        wc.hInstance = core_api::get_my_instance();
        wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
        wc.hbrBackground = HBRUSH(COLOR_BTNFACE + 1);
        wc.lpszClassName = L"foo_clap_radio_prompt";
        RegisterClassExW(&wc);
        NONCLIENTMETRICSW ncm{sizeof(ncm)};
        SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(ncm), &ncm, 0);
        g_font = CreateFontIndirectW(&ncm.lfMessageFont);
        registered = true;
    }
    HDC dc = GetDC(nullptr);
    const int dpi = GetDeviceCaps(dc, LOGPIXELSY);
    ReleaseDC(nullptr, dc);
    RECT rc{0, 0, MulDiv(480, dpi, 96), MulDiv(168, dpi, 96)};
    const DWORD style = WS_POPUP | WS_CAPTION | WS_SYSMENU;
    AdjustWindowRectEx(&rc, style, FALSE, WS_EX_DLGMODALFRAME);
    HWND owner = core_api::get_main_window();
    RECT o{};
    GetWindowRect(owner, &o);
    const int w = rc.right - rc.left, hh = rc.bottom - rc.top;
    g_dlg = CreateWindowExW(WS_EX_DLGMODALFRAME | WS_EX_CONTROLPARENT, L"foo_clap_radio_prompt",
                            L"CLAP Radio: playlist from description", style, o.left + ((o.right - o.left) - w) / 2,
                            o.top + ((o.bottom - o.top) - hh) / 2, w, hh, owner, nullptr, core_api::get_my_instance(),
                            nullptr);
    if (!g_dlg) return;
    modeless_dialog_manager::g_add(g_dlg);
    g_prompt_dark = std::make_unique<fb2k::CCoreDarkModeHooks>();
    g_prompt_dark->AddDialogWithControls(g_dlg);
    ShowWindow(g_dlg, SW_SHOWNORMAL);
    SetFocus(g_edit);
}

void shutdown() {
    g_quitting = true;
    if (g_dlg) DestroyWindow(g_dlg);
    if (g_prompt_thread.joinable()) g_prompt_thread.join();
    g_radio = RadioSession{};
    g_text.reset();
}

}  // namespace clapradio::features
