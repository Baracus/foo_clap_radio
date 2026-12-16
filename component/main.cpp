// foo_clap_radio: CLAP Radio for foobar2000. MIT licence.
// Library > CLAP Radio > Analyse library downloads the model on first use, then analyses every Media Library track in
// the background (pause / cancel / resume); new and changed tracks follow automatically. The analysed tracks feed the
// radio, "Playlist like these" and "Playlist from description". The component writes only to
// <profile>\foo_clap_radio and never touches music files.
#include "analyzer.h"
#include "common.h"
#include "features.h"
#include "progress_window.h"

using namespace clapradio;

DECLARE_COMPONENT_VERSION("CLAP Radio", "1.0.0",
                          "CLAP Radio for foobar2000\n"
                          "CLAP audio embeddings for radio, \"more like these\" and text-prompt playlists.\n"
                          "Right-click > CLAP Radio: Start CLAP Radio, Playlist like these. Library > CLAP Radio: Playlist from "
                          "description, Analyse library. Settings: Preferences > Tools > CLAP Radio.\n\n"
                          "Data: <profile>\\foo_clap_radio (database, model files, logs). Music files are only read.\n\n"
                          "ONNX Runtime (MIT), DirectML (Microsoft), LAION CLAP model (Apache-2.0, ONNX export by "
                          "Xenova), SQLite (public domain), r8brain-free (MIT), nlohmann/json (MIT).\n\n"
                          "CLAP Radio is open source under the MIT licence.");

VALIDATE_COMPONENT_FILENAME("foo_clap_radio.dll");

namespace {

// Set once the user has started an analysis: from then on the library is kept up to date automatically.
// {6B1E2F43-8D5A-4C71-9E3B-2A4F0D6C8B15}
constexpr GUID guid_cfg_enabled = {0x6b1e2f43, 0x8d5a, 0x4c71, {0x9e, 0x3b, 0x2a, 0x4f, 0x0d, 0x6c, 0x8b, 0x15}};
cfg_bool cfg_enabled(guid_cfg_enabled, false);

// ------------------------------------------------------------------------------------------------ main menu

// {4E0C8A5B-2B8B-4C5E-9F1B-6B7D3C2A9E01}
constexpr GUID guid_group = {0x4e0c8a5b, 0x2b8b, 0x4c5e, {0x9f, 0x1b, 0x6b, 0x7d, 0x3c, 0x2a, 0x9e, 0x01}};
// {9A3F5D21-7C4E-4B8A-A6D2-1E5F8B0C3D47}
constexpr GUID guid_cmd_analyse = {0x9a3f5d21, 0x7c4e, 0x4b8a, {0xa6, 0xd2, 0x1e, 0x5f, 0x8b, 0x0c, 0x3d, 0x47}};
// {1F7C3B90-64A2-4E8D-B5C1-7D93E0A2F468}
constexpr GUID guid_cmd_failed = {0x1f7c3b90, 0x64a2, 0x4e8d, {0xb5, 0xc1, 0x7d, 0x93, 0xe0, 0xa2, 0xf4, 0x68}};

mainmenu_group_popup_factory g_group(guid_group, mainmenu_groups::library, mainmenu_commands::sort_priority_dontcare,
                                     "CLAP Radio");

void start_analysis() {
    if (!cfg_enabled) {
        cfg_enabled = true;
        log("analysis enabled: new and changed tracks are analysed automatically from now on");
    }
    show_progress_window();
    if (!Analyzer::get().busy()) Analyzer::get().queue_library(true);
}

// {7D2A9C14-3E85-4B6F-A0D1-92C4E6B8F350}
constexpr GUID guid_cmd_prompt = {0x7d2a9c14, 0x3e85, 0x4b6f, {0xa0, 0xd1, 0x92, 0xc4, 0xe6, 0xb8, 0xf3, 0x50}};
// {E4B61F08-2C97-4D3A-8B5E-0F1A7C9D2E63}
constexpr GUID guid_cmd_stop = {0xe4b61f08, 0x2c97, 0x4d3a, {0x8b, 0x5e, 0x0f, 0x1a, 0x7c, 0x9d, 0x2e, 0x63}};

class clap_mainmenu : public mainmenu_commands {
public:
    enum { cmd_prompt, cmd_stop, cmd_analyse, cmd_failed, cmd_total };
    t_uint32 get_command_count() override { return cmd_total; }
    GUID get_command(t_uint32 i) override {
        switch (i) {
            case cmd_prompt: return guid_cmd_prompt;
            case cmd_stop: return guid_cmd_stop;
            case cmd_analyse: return guid_cmd_analyse;
            default: return guid_cmd_failed;
        }
    }
    void get_name(t_uint32 i, pfc::string_base& out) override {
        switch (i) {
            case cmd_prompt: out = "Playlist from description..."; break;
            case cmd_stop: out = "Stop radio"; break;
            case cmd_analyse: out = "Analyse library"; break;
            default: out = "Show files that failed analysis";
        }
    }
    bool get_description(t_uint32 i, pfc::string_base& out) override {
        switch (i) {
            case cmd_prompt: out = "Creates a playlist from a text description, e.g. \"calm solo piano\"."; break;
            case cmd_stop: out = "Stops topping up the CLAP Radio playlist."; break;
            case cmd_analyse:
                out = "Analyses every Media Library track in the background (first run downloads the 748 MB model). "
                      "Shows progress if it is already running.";
                break;
            default: out = "Opens the list of files that could not be decoded.";
        }
        return true;
    }
    bool get_display(t_uint32 i, pfc::string_base& text, t_uint32& flags) override {
        flags = (i == cmd_stop && !features::radio_active()) ? flag_disabled : 0;
        get_name(i, text);
        return true;
    }
    GUID get_parent() override { return guid_group; }
    void execute(t_uint32 i, service_ptr_t<service_base>) override {
        switch (i) {
            case cmd_prompt: features::show_prompt_dialog(); break;
            case cmd_stop: features::stop_radio(); break;
            case cmd_analyse: start_analysis(); break;
            default: {
                const auto p = data_dir() / L"failed.log";
                if (!fs::exists(p)) {
                    popup_message::g_show("No file has failed analysis.", "CLAP Radio");
                    return;
                }
                ShellExecuteW(core_api::get_main_window(), L"open", p.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            }
        }
    }
};
mainmenu_commands_factory_t<clap_mainmenu> g_mainmenu;

// ------------------------------------------------------------------------------------------------ context menu

// {5A0E7B3C-91D4-4F28-B6A3-C2E8D1F04975}
constexpr GUID guid_ctx_group = {0x5a0e7b3c, 0x91d4, 0x4f28, {0xb6, 0xa3, 0xc2, 0xe8, 0xd1, 0xf0, 0x49, 0x75}};
// {3C8D2E71-A95B-4F03-8E6C-51B7F2D90A34}
constexpr GUID guid_ctx_analyse = {0x3c8d2e71, 0xa95b, 0x4f03, {0x8e, 0x6c, 0x51, 0xb7, 0xf2, 0xd9, 0x0a, 0x34}};
// {B83F1D62-0A4E-4C95-9E17-6D2B5F8A03C1}
constexpr GUID guid_ctx_radio = {0xb83f1d62, 0x0a4e, 0x4c95, {0x9e, 0x17, 0x6d, 0x2b, 0x5f, 0x8a, 0x03, 0xc1}};
// {29C5E0A7-6B31-4D8F-A4E2-7F90B3C16D58}
constexpr GUID guid_ctx_like = {0x29c5e0a7, 0x6b31, 0x4d8f, {0xa4, 0xe2, 0x7f, 0x90, 0xb3, 0xc1, 0x6d, 0x58}};

contextmenu_group_popup_factory g_ctx_group(guid_ctx_group, contextmenu_groups::root, "CLAP Radio", 0);

class clap_contextmenu : public contextmenu_item_simple {
public:
    enum { ctx_radio, ctx_like, ctx_analyse, ctx_total };
    unsigned get_num_items() override { return ctx_total; }
    void get_item_name(unsigned i, pfc::string_base& out) override {
        out = i == ctx_radio ? "Start CLAP Radio" : i == ctx_like ? "Playlist like these" : "Analyse selected tracks";
    }
    GUID get_parent() override { return guid_ctx_group; }
    GUID get_item_guid(unsigned i) override {
        return i == ctx_radio ? guid_ctx_radio : i == ctx_like ? guid_ctx_like : guid_ctx_analyse;
    }
    bool get_item_description(unsigned i, pfc::string_base& out) override {
        out = i == ctx_radio  ? "Starts an endless radio in the \"CLAP Radio\" playlist from the selected track."
              : i == ctx_like ? "Creates a playlist of tracks that sound like the selection."
                              : "Analyses the selected tracks for CLAP Radio (skips tracks already analysed).";
        return true;
    }
    void context_command(unsigned i, metadb_handle_list_cref data, const GUID&) override {
        switch (i) {
            case ctx_radio: features::start_radio(data); break;
            case ctx_like: features::like_these(data); break;
            default:
                show_progress_window();
                Analyzer::get().queue_items(data, true);
        }
    }
};
contextmenu_item_factory_t<clap_contextmenu> g_contextmenu;
// ------------------------------------------------------------------------------------------------ library changes

class clap_library_callback : public library_callback_v2 {
public:
    void on_items_added(metadb_handle_list_cref items) override {
        if (cfg_enabled) Analyzer::get().queue_items(items, true);
    }
    void on_items_removed(metadb_handle_list_cref items) override { Analyzer::get().forget_items(items); }
    void on_items_modified(metadb_handle_list_cref items) override {
        // Tag edits rewrite the file too; the worker re-analyses only if size or modified time changed.
        if (cfg_enabled && !library_callback::is_modified_from_hook()) Analyzer::get().queue_items(items, true);
    }
    void on_items_modified_v2(metadb_handle_list_cref items, metadb_io_callback_v2_data&) override {
        on_items_modified(items);
    }
    void on_library_initialized() override { catch_up(); }

    static void catch_up() {
        // Resume an interrupted analysis and pick up changes made while foobar2000 was closed.
        static bool done = false;
        if (done || !cfg_enabled) return;
        done = true;
        log("checking the library for tracks that still need analysis");
        Analyzer::get().queue_library(true);
    }
};
library_callback_factory_t<clap_library_callback> g_library_callback;

// ------------------------------------------------------------------------------------------------ init / quit

class clap_initquit : public initquit {
public:
    void on_init() override {
        log(std::string("component ") + kVersion + " loaded from " + u8(component_dir()));
        Analyzer::get().start();
        library_manager_v4::ptr lm;
        if (library_manager_v4::tryGet(lm) && lm->is_initialized()) clap_library_callback::catch_up();
    }
    void on_quit() override {
        close_progress_window();
        features::shutdown();
        Analyzer::get().stop();
        log("component unloading");
    }
};
initquit_factory_t<clap_initquit> g_initquit;

}  // namespace
