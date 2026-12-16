#pragma once
// Analysis pipeline: a pool of decode threads (clips + front end) feeds a bounded queue; the calling thread runs
// the encoder in batches and hands results to the sink. The clip source is injected, so the CLI decodes with
// dr_libs and the foobar component with its own input API.
#include <atomic>
#include <functional>
#include <string>
#include <vector>

#include "model.h"

namespace clap {

struct PipelineOptions {
    int decode_threads = 4;
    int batch_tracks = 8;     // tracks per encoder call (x clips_per_track clips)
    int clips_per_track = 4;  // short tracks repeat their clip
    int queue_tracks = 64;
    bool low_priority = true;
};

struct PipelineStats {
    size_t ok = 0, failed = 0;
    double wall_s = 0, inference_s = 0, decode_thread_s = 0;
};

class AnalysisPipeline {
public:
    // Returns mono clips at the model's sampling rate (each <= one clip long). May throw: the track fails.
    using ClipSource = std::function<std::vector<std::vector<float>>(size_t index)>;
    // Called on the calling thread. vectors: [clips_per_track][dim] normalised, or nullptr with an error.
    using Sink = std::function<void(size_t index, const float* vectors, int clips, int dim, const std::string& error)>;

    AnalysisPipeline(ClapModel& model, PipelineOptions o) : m_(model), o_(o) {}
    PipelineStats run(size_t count, const ClipSource& source, const Sink& sink,
                      const std::atomic<bool>* cancel = nullptr);

private:
    ClapModel& m_;
    PipelineOptions o_;
};

}  // namespace clap
