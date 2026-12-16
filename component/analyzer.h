#pragma once
// Library analysis inside foobar2000. One worker thread owns the database and the model; it downloads the model on
// first use, then runs clap::AnalysisPipeline with decode threads that read audio through foobar's own decoders.
// Music files are only ever opened for reading.
#include "common.h"
#include "index.h"

#include <atomic>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

namespace Ort {
struct Env;
}
namespace clap {
class ClapModel;
class Store;
}  // namespace clap

namespace clapradio {

// ONNX Runtime + DirectML loaded by full path from the component folder on first use. Thread-safe.
Ort::Env& ort_env();

// Analysed tracks in RAM for the playlist features. Immutable once published; replaced as a whole.
struct IndexSnapshot {
    clap::VectorIndex ix;
    std::vector<metadb_handle_ptr> handles;  // handles[i] is track i of ix
};

enum class Phase { Idle, Checking, Downloading, LoadingModel, Analysing, Done, Cancelled, Error };

struct ProgressSnapshot {
    Phase phase = Phase::Idle;
    bool paused = false;
    uint64_t dl_done = 0, dl_total = 0;
    size_t total = 0, done = 0, failed = 0;
    double elapsed_s = 0, rate = 0;  // tracks per second while analysing (pauses excluded)
    std::string current, message, provider;
    int64_t db_ok = -1, db_failed = -1;
};

class Analyzer {
public:
    static Analyzer& get();

    void start();  // initquit::on_init
    void stop();   // initquit::on_quit: cancels and joins

    // Main thread. Queues the whole Media Library; tracks already analysed are skipped by the worker.
    // `user`: started from the menu (allows the model download).
    void queue_library(bool user);
    void queue_items(metadb_handle_list_cref items, bool user);  // new/changed (library callback) or selected
    void forget_items(metadb_handle_list_cref items);  // removed from the library

    void set_paused(bool p);
    bool paused() const { return paused_; }
    void cancel();  // stops the current run; pending tracks are picked up again next time
    bool busy() const;
    ProgressSnapshot snapshot();
    // Latest index of analysed tracks; null until the first one is loaded or if nothing is analysed yet.
    std::shared_ptr<const IndexSnapshot> index();

private:
    Analyzer() = default;
    void run();
    void process(std::vector<metadb_handle_ptr> items, bool allow_download);
    bool ensure_model(bool allow_download);
    void set_phase(Phase p, const std::string& msg = {});
    void rebuild_index();
    std::mutex index_mu_;
    std::shared_ptr<const IndexSnapshot> index_;

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false;
    std::vector<metadb_handle_ptr> pending_;
    std::vector<std::pair<std::string, int>> removals_;
    bool pending_user_ = false;

    std::atomic<bool> cancel_{false}, paused_{false}, running_{false};
    std::atomic<int> phase_{int(Phase::Idle)};
    std::atomic<uint64_t> dl_done_{0}, dl_total_{0};
    std::atomic<size_t> total_{0}, done_{0}, failed_{0};
    std::atomic<double> active_s_{0};
    std::chrono::steady_clock::time_point run_start_;
    std::mutex text_mu_;
    std::string current_, message_, provider_;
    std::atomic<int64_t> db_ok_{-1}, db_failed_{-1};

    std::unique_ptr<clap::Store> store_;
    std::unique_ptr<clap::ClapModel> model_;
};

}  // namespace clapradio
