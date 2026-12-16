#include "analyzer.h"

#include <algorithm>
#include <chrono>
#include <format>

#include "audio_io.h"
#include "inference.h"
#include "model.h"
#include "model_fetch.h"
#include "pipeline.h"
#include "store.h"
#include "vecmath.h"

namespace clapradio {

using Clock = std::chrono::steady_clock;

namespace {


const std::string& model_id() {
    static const std::string id = u8(std::wstring(kModelId));
    return id;
}

// One track, read through foobar's decoders: the decoder is opened once and seeks to each clip.
class TrackDecoder {
public:
    TrackDecoder(const metadb_handle_ptr& h, abort_callback& abort) : h_(h), abort_(abort) {}

    clap::DecodedAudio decode(double start_s, double len_s) {
        if (!dec_) {
            input_entry::g_open_for_decoding(dec_, nullptr, h_->get_path(), abort_);
            dec_->initialize(h_->get_subsong_index(), input_flag_no_looping, abort_);
            pos_ = 0;
        }
        if (start_s != pos_) {
            if (!dec_->can_seek()) throw std::runtime_error("decoder cannot seek");
            dec_->seek(start_s, abort_);
        }
        clap::DecodedAudio out;
        size_t frames = 0, want = 0;
        audio_chunk_impl chunk;
        while (dec_->run(chunk, abort_)) {
            const unsigned ch = chunk.get_channels(), sr = chunk.get_srate();
            if (ch == 0 || sr == 0) continue;
            if (out.channels == 0) {
                out.channels = ch;
                out.sample_rate = sr;
                want = len_s > 0 ? size_t(len_s * sr + 0.5) : 0;
                out.interleaved.reserve(want ? want * ch : size_t(sr) * ch * 30);
            } else if (ch != out.channels || sr != out.sample_rate) {
                break;  // format change mid-track: use what we have
            }
            const audio_sample* d = chunk.get_data();
            const size_t n = chunk.get_sample_count();
            const size_t take = want ? std::min(n, want - frames) : n;
            for (size_t i = 0; i < take * ch; ++i) out.interleaved.push_back(float(d[i]));
            frames += take;
            if (want && frames >= want) break;
        }
        if (out.channels == 0) throw std::runtime_error("decoder returned no audio");
        out.duration_s = h_->get_length();
        pos_ = -1;  // decoder position is no longer start_s + len_s exactly; always seek next time
        return out;
    }

private:
    metadb_handle_ptr h_;
    abort_callback& abort_;
    input_decoder::ptr dec_;
    double pos_ = 0;
};

std::string meta(const metadb_info_container::ptr& info, const char* field) {
    if (!info.is_valid()) return {};
    const char* v = info->info().meta_get(field, 0);
    return v ? v : "";
}

}  // namespace

Ort::Env& ort_env() {
    static std::mutex mu;
    static Ort::Env* env = nullptr;  // created once, intentionally never destroyed (no ORT teardown at DLL unload)
    std::lock_guard l(mu);
    if (!env) {
        auto info = clap::init_runtime(component_dir(), component_dir(), true);
        env = new Ort::Env(ORT_LOGGING_LEVEL_ERROR, "foo_clap_radio");
        log("ONNX Runtime " + info.ort_version + " from " + u8(info.ort_path) + "; DirectML " +
            info.dml_file_version + " from " + u8(info.dml_path));
    }
    return *env;
}

Analyzer& Analyzer::get() {
    static Analyzer* a = new Analyzer();  // leaked on purpose: outlives static destruction
    return *a;
}

void Analyzer::start() {
    quit_ = false;
    thread_ = std::thread([this] { run(); });
}

void Analyzer::stop() {
    {
        std::lock_guard l(mu_);
        quit_ = true;
    }
    cancel_ = true;
    paused_ = false;
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    model_.reset();
    store_.reset();
}

void Analyzer::queue_library(bool user) {
    metadb_handle_list all;
    library_manager::get()->get_all_items(all);
    {
        std::lock_guard l(mu_);
        pending_.reserve(pending_.size() + all.get_count());
        for (size_t i = 0; i < all.get_count(); ++i) pending_.push_back(all[i]);
        pending_user_ = pending_user_ || user;
    }
    if (user) {
        cancel_ = false;
        paused_ = false;
    }
    cv_.notify_all();
}

void Analyzer::queue_items(metadb_handle_list_cref items, bool user) {
    {
        std::lock_guard l(mu_);
        for (size_t i = 0; i < items.get_count(); ++i) pending_.push_back(items[i]);
        pending_user_ = pending_user_ || user;
    }
    cv_.notify_all();
}

void Analyzer::forget_items(metadb_handle_list_cref items) {
    {
        std::lock_guard l(mu_);
        for (size_t i = 0; i < items.get_count(); ++i)
            removals_.emplace_back(items[i]->get_path(), int(items[i]->get_subsong_index()));
    }
    cv_.notify_all();
}

void Analyzer::set_paused(bool p) { paused_ = p; }

void Analyzer::cancel() {
    cancel_ = true;
    paused_ = false;
    {
        std::lock_guard l(mu_);
        pending_.clear();
        pending_user_ = false;
    }
    cv_.notify_all();
}

bool Analyzer::busy() const { return running_; }

void Analyzer::set_phase(Phase p, const std::string& msg) {
    phase_ = int(p);
    std::lock_guard l(text_mu_);
    message_ = msg;
    if (p != Phase::Analysing) current_.clear();
}

ProgressSnapshot Analyzer::snapshot() {
    ProgressSnapshot s;
    s.phase = Phase(phase_.load());
    s.paused = paused_;
    s.dl_done = dl_done_;
    s.dl_total = dl_total_;
    s.total = total_;
    s.done = done_;
    s.failed = failed_;
    s.elapsed_s = active_s_;
    s.rate = s.elapsed_s > 1 ? double(s.done) / s.elapsed_s : 0;
    s.db_ok = db_ok_;
    s.db_failed = db_failed_;
    std::lock_guard l(text_mu_);
    s.current = current_;
    s.message = message_;
    s.provider = provider_;
    return s;
}

std::shared_ptr<const IndexSnapshot> Analyzer::index() {
    std::lock_guard l(index_mu_);
    return index_;
}

void Analyzer::rebuild_index() {
    const auto t0 = Clock::now();
    auto rows = store_->load(model_id(), clap::ClapFrontEnd::kVersion, true);
    std::shared_ptr<IndexSnapshot> snap;
    if (!rows.empty()) {
        snap = std::make_shared<IndexSnapshot>();
        snap->ix.build(rows);
        rows.clear();
        rows.shrink_to_fit();
        auto db = metadb::get();
        snap->handles.resize(snap->ix.size());
        for (size_t i = 0; i < snap->ix.size(); ++i)
            snap->handles[i] = db->handle_create(snap->ix.info(i).path.c_str(), uint32_t(snap->ix.info(i).subsong));
    }
    {
        std::lock_guard l(index_mu_);
        index_ = snap;
    }
    log(std::format("playlist index: {} tracks loaded in {:.1f} s", snap ? snap->ix.size() : 0,
                    std::chrono::duration<double>(Clock::now() - t0).count()));
}

void Analyzer::run() {
    SetThreadDescription(GetCurrentThread(), L"foo_clap_radio analysis");
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    try {
        store_ = std::make_unique<clap::Store>(data_dir() / L"clap_radio.db");
        db_ok_ = store_->count(clap::TrackRecord::Ok);
        db_failed_ = store_->count(clap::TrackRecord::Failed);
        rebuild_index();
    } catch (const std::exception& e) {
        log(std::string("cannot open the database: ") + e.what());
        set_phase(Phase::Error, std::string("Cannot open the database: ") + e.what());
        return;
    }
    for (;;) {
        std::vector<metadb_handle_ptr> items;
        std::vector<std::pair<std::string, int>> removals;
        bool user = false;
        {
            std::unique_lock l(mu_);
            cv_.wait(l, [&] { return quit_ || !pending_.empty() || !removals_.empty(); });
            if (quit_) break;
            items.swap(pending_);
            removals.swap(removals_);
            user = pending_user_;
            pending_user_ = false;
        }
        try {
            if (!removals.empty()) {
                store_->begin();
                for (auto& [p, s] : removals) store_->remove(p, s);
                store_->commit();
                db_ok_ = store_->count(clap::TrackRecord::Ok);
                db_failed_ = store_->count(clap::TrackRecord::Failed);
            }
            const int64_t before = db_ok_;
            if (!items.empty()) {
                cancel_ = false;
                running_ = true;
                process(std::move(items), user);
            }
            if (!removals.empty() || db_ok_ != before) rebuild_index();
        } catch (const std::exception& e) {
            log(std::string("analysis stopped: ") + e.what());
            set_phase(Phase::Error, e.what());
        }
        running_ = false;
    }
}

bool Analyzer::ensure_model(bool allow_download) {
    if (model_) return true;
    const fs::path dir = model_dir();
    if (!model_present(dir)) {
        if (!allow_download) {
            log("model files missing; use Library > CLAP Radio > Analyse library to download them");
            set_phase(Phase::Idle);
            return false;
        }
        set_phase(Phase::Downloading, "Downloading the model files");
        log(std::format("downloading model files ({:.0f} MB) to {}", model_total_bytes() / 1048576.0, u8(dir)));
        dl_total_ = model_total_bytes();
        try {
            download_model(dir, cancel_, [&](uint64_t d, uint64_t t) {
                dl_done_ = d;
                dl_total_ = t;
                while (paused_ && !cancel_) Sleep(200);
            });
        } catch (const std::exception& e) {
            if (cancel_) {
                set_phase(Phase::Cancelled, "Download cancelled; it resumes where it stopped next time");
                log("model download cancelled");
            } else {
                set_phase(Phase::Error, std::string("Model download failed: ") + e.what());
                log(std::string("model download failed: ") + e.what());
            }
            return false;
        }
        log("model files downloaded and verified");
    }
    set_phase(Phase::LoadingModel, "Starting the model on the GPU");
    const auto t0 = Clock::now();
    model_ = std::make_unique<clap::ClapModel>(ort_env(), dir, clap::Provider::DirectML);
    const bool dml = model_->provider() == clap::Provider::DirectML;
    {
        std::lock_guard l(text_mu_);
        provider_ = dml ? "GPU (DirectML)" : "CPU";
    }
    log(std::format("model {} ready on {} in {:.1f} s{}", model_->model_id(), dml ? "DirectML" : "CPU",
                    std::chrono::duration<double>(Clock::now() - t0).count(),
                    model_->fallback_reason().empty() ? "" : " (DirectML failed: " + model_->fallback_reason() + ")"));
    return true;
}

void Analyzer::process(std::vector<metadb_handle_ptr> items, bool allow_download) {
    // De-duplicate (the library and the callback can both queue a track) and keep only what needs work.
    std::sort(items.begin(), items.end(), [](auto& a, auto& b) { return a.get_ptr() < b.get_ptr(); });
    items.erase(std::unique(items.begin(), items.end(), [](auto& a, auto& b) { return a.get_ptr() == b.get_ptr(); }),
                items.end());
    set_phase(Phase::Checking, std::format("Checking {} tracks", items.size()));

    struct Job {
        metadb_handle_ptr h;
        std::string path;
        int subsong;
        int64_t size, mtime;
        double duration;
    };
    std::vector<Job> jobs;
    for (auto& h : items) {
        if (cancel_) break;
        const t_filestats st = h->get_filestats();
        Job j{h, h->get_path(), int(h->get_subsong_index()),
              st.m_size == filesize_invalid ? 0 : int64_t(st.m_size),
              st.m_timestamp == filetimestamp_invalid ? 0 : int64_t(st.m_timestamp), h->get_length()};
        if (store_->needs_analysis(j.path, j.subsong, j.size, j.mtime, model_id(), clap::ClapFrontEnd::kVersion))
            jobs.push_back(std::move(j));
    }
    if (cancel_) {
        set_phase(Phase::Cancelled, "Cancelled");
        return;
    }
    if (jobs.empty()) {
        if (allow_download) {
            set_phase(Phase::Done, "Every track in the library is analysed");
            log("library is up to date");
        } else {
            set_phase(Phase::Idle);
        }
        return;
    }
    // Library order is roughly folder order: keeps the disk reading album by album
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
        return a.path != b.path ? a.path < b.path : a.subsong < b.subsong;
    });
    log(std::format("{} tracks to analyse", jobs.size()));
    if (!ensure_model(allow_download)) return;

    total_ = jobs.size();
    done_ = 0;
    failed_ = 0;
    active_s_ = 0;
    set_phase(Phase::Analysing);

    const auto& cfg = model_->frontend().config();
    const double clip_s = cfg.nb_max_samples / double(cfg.sampling_rate);
    clap::PipelineOptions po;
    po.decode_threads = std::clamp(int(std::thread::hardware_concurrency()) / 2, 2, 8);
    po.batch_tracks = 8;
    po.low_priority = true;
    clap::AnalysisPipeline pipe(*model_, po);

    abort_callback_impl abort;
    std::atomic<bool> stop_watch{false};
    std::thread watcher([&] {  // turns cancel into a decoder abort, and keeps the time counter (pauses excluded)
        auto last = Clock::now();
        while (!stop_watch) {
            Sleep(100);
            const auto now = Clock::now();
            if (!paused_) active_s_ = active_s_ + std::chrono::duration<double>(now - last).count();
            last = now;
            if (cancel_ && !abort.is_aborting()) abort.abort();
        }
    });

    size_t since_commit = 0;
    store_->begin();
    const auto stats = pipe.run(
        jobs.size(),
        [&](size_t i) {
            while (paused_ && !cancel_) Sleep(200);
            if (cancel_) throw std::runtime_error("cancelled");
            const Job& j = jobs[i];
            {
                pfc::string8 shown;
                filesystem::g_get_display_path(j.path.c_str(), shown);
                std::lock_guard l(text_mu_);
                current_ = shown.get_ptr();
            }
            if (j.duration <= 0) throw std::runtime_error("unknown track length");
            TrackDecoder dec(j.h, abort);
            return clap::extract_clips(
                j.duration, [&](double s, double len) { return dec.decode(s, len); }, po.clips_per_track, clip_s,
                cfg.sampling_rate);
        },
        [&](size_t i, const float* v, int k, int d, const std::string& err) {
            while (paused_ && !cancel_) Sleep(200);  // also hold the GPU side, so a pause takes effect at once
            if (!v && cancel_) return;              // aborted decodes are not failures
            const Job& j = jobs[i];
            clap::TrackRecord r;
            r.path = j.path;
            r.subsong = j.subsong;
            r.size = j.size;
            r.mtime = j.mtime;
            r.duration = j.duration;
            metadb_info_container::ptr info;
            j.h->get_info_ref(info);
            r.artist = meta(info, "artist");
            r.album = meta(info, "album");
            r.title = meta(info, "title");
            r.model_id = model_->model_id();
            r.frontend_version = clap::ClapFrontEnd::kVersion;
            if (v) {
                r.status = clap::TrackRecord::Ok;
                r.clips = k;
                r.dim = d;
                r.vectors.resize(size_t(k) * d);
                clap::to_half(v, r.vectors.data(), r.vectors.size());
            } else {
                r.status = clap::TrackRecord::Failed;
                r.error = err;
                ++failed_;
                log_failed(j.path, err);
            }
            store_->put(r);
            ++done_;
            if (++since_commit >= 64) {  // at most 64 results lost on a crash
                store_->commit();
                db_ok_ = store_->count(clap::TrackRecord::Ok);
                db_failed_ = store_->count(clap::TrackRecord::Failed);
                if (done_ % 2048 < 64) rebuild_index();  // playlists can use new tracks during a long first run
                store_->begin();
                since_commit = 0;
            }
        },
        &cancel_);
    store_->commit();
    stop_watch = true;
    watcher.join();
    db_ok_ = store_->count(clap::TrackRecord::Ok);
    db_failed_ = store_->count(clap::TrackRecord::Failed);

    const std::string summary =
        std::format("{} of {} tracks analysed in {}, {} failed ({:.1f} tracks/s, inference {:.0f} s)", done_.load(),
                    jobs.size(), format_duration(active_s_), failed_.load(),
                    active_s_ > 0 ? done_ / active_s_ : 0.0, stats.inference_s);
    log(summary + (cancel_ ? " - cancelled" : ""));
    if (failed_) log("failed files are listed in " + u8(data_dir() / L"failed.log"));
    set_phase(cancel_ ? Phase::Cancelled : Phase::Done,
              cancel_ ? "Cancelled. The next run continues where this one stopped." : summary);
}

}  // namespace clapradio
