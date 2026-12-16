#include "pipeline.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace clap {

namespace {
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
}  // namespace

PipelineStats AnalysisPipeline::run(size_t count, const ClipSource& source, const Sink& sink,
                                    const std::atomic<bool>* cancel) {
    const auto& cfg = m_.frontend().config();
    const int T = cfg.num_frames(), F = cfg.feature_size, K = o_.clips_per_track;
    const size_t mel_size = size_t(T) * F;
    struct Item {
        size_t idx = 0;
        std::vector<float> mels;
        std::string error;
    };
    std::mutex mu;
    std::condition_variable cv_items, cv_space;
    std::deque<Item> q;
    std::atomic<size_t> next{0};
    int workers_left = std::max(1, o_.decode_threads);
    PipelineStats st;
    auto t_start = Clock::now();
    auto stop = [&] { return cancel && cancel->load(); };

    std::vector<std::thread> pool;
    for (int w = 0; w < std::max(1, o_.decode_threads); ++w)
        pool.emplace_back([&] {
            if (o_.low_priority) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            for (;;) {
                if (stop()) break;
                const size_t i = next++;
                if (i >= count) break;
                Item it;
                it.idx = i;
                auto t0 = Clock::now();
                try {
                    auto clips = source(i);
                    if (clips.empty()) throw std::runtime_error("no audio");
                    while (int(clips.size()) < K) clips.push_back(clips[clips.size() % clips.size()]);
                    it.mels.resize(size_t(K) * mel_size);
                    for (int k = 0; k < K; ++k)
                        m_.frontend().compute(clips[size_t(k)].data(), clips[size_t(k)].size(),
                                              it.mels.data() + size_t(k) * mel_size);
                } catch (const std::exception& e) {
                    it.mels.clear();
                    it.error = e.what();
                }
                std::unique_lock l(mu);
                st.decode_thread_s += secs(t0);
                cv_space.wait(l, [&] { return int(q.size()) < o_.queue_tracks || stop(); });
                q.push_back(std::move(it));
                cv_items.notify_one();
            }
            std::lock_guard l(mu);
            --workers_left;
            cv_items.notify_one();
        });

    std::vector<float> batch;
    std::vector<size_t> batch_idx;
    auto flush = [&] {
        if (batch_idx.empty()) return;
        auto t0 = Clock::now();
        std::vector<float> e;
        std::string err;
        try {
            e = m_.embed_mels(batch.data(), int64_t(batch_idx.size()) * K);
        } catch (const std::exception& ex) {
            err = std::string("inference: ") + ex.what();
        }
        st.inference_s += secs(t0);
        const int D = e.empty() ? 0 : int(e.size() / (batch_idx.size() * size_t(K)));
        for (size_t b = 0; b < batch_idx.size(); ++b) {
            if (err.empty()) {
                sink(batch_idx[b], e.data() + b * size_t(K) * size_t(D), K, D, {});
                ++st.ok;
            } else {
                sink(batch_idx[b], nullptr, 0, 0, err);
                ++st.failed;
            }
        }
        batch.clear();
        batch_idx.clear();
    };
    for (;;) {
        Item it;
        {
            std::unique_lock l(mu);
            cv_items.wait(l, [&] { return !q.empty() || workers_left == 0; });
            if (q.empty()) break;
            it = std::move(q.front());
            q.pop_front();
            cv_space.notify_one();
        }
        if (stop()) {
            cv_space.notify_all();
            continue;  // drain; nothing more is written
        }
        if (it.mels.empty()) {
            sink(it.idx, nullptr, 0, 0, it.error);
            ++st.failed;
            continue;
        }
        batch.insert(batch.end(), it.mels.begin(), it.mels.end());
        batch_idx.push_back(it.idx);
        if (int(batch_idx.size()) >= o_.batch_tracks) flush();
    }
    if (!stop()) flush();
    for (auto& t : pool) t.join();
    st.wall_s = secs(t_start);
    return st;
}

}  // namespace clap
