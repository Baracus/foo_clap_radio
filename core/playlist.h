#pragma once
// Playlist engine shared by radio, "like these" and text prompts:
// query vector -> rank library -> filter (played, artist/album gap, duplicate recordings, user predicate)
// -> z-score the candidate pool -> softmax sampling with a temperature from the adventurousness setting.
#include <functional>
#include <random>
#include <unordered_set>
#include <vector>

#include "index.h"

namespace clap {

struct PlaylistParams {
    int length = 50;
    int pool = 200;           // candidate pool size after filtering
    int artist_gap = 10;      // artist not repeated within the last N picks
    int album_gap = 20;
    double adventurousness = 0.5;  // 0..1
    double alpha = 0.3;       // radio: anchor follow rate
    double beta = 0.2;        // radio: seed gravity
    double gamma = 0.3;       // radio: skip penalty
    double temperature() const;  // softmax temperature over z-scores
};

using TrackFilter = std::function<bool(size_t)>;  // false = never pick (e.g. the user's foobar query)

class PlaylistEngine {
public:
    PlaylistEngine(const VectorIndex& index, PlaylistParams p, uint64_t seed = std::random_device{}());

    // "Playlist like these": seeds are excluded from the result; spread-out seeds are split into clusters whose
    // centroids take turns. Ordered as a nearest-neighbour chain from the best match.
    std::vector<size_t> like_these(const std::vector<size_t>& seeds, const TrackFilter& filter = {});
    // From a seed vector that is not in the index (e.g. a file analysed on the fly): mean-of-clips vector.
    std::vector<size_t> like_vector(const std::vector<float>& mean_of_clips_vec, const TrackFilter& filter = {});
    // "Playlist from description": text embedding (normalised); tracks scored by their best clip.
    std::vector<size_t> from_text(const std::vector<float>& text_embedding, const TrackFilter& filter = {});

    // Clusters used by like_these (exposed for tests)
    std::vector<std::vector<size_t>> cluster_seeds(const std::vector<size_t>& seeds) const;

    struct History {
        std::vector<size_t> picks;               // in play order
        std::unordered_set<size_t> blocked;      // played, queued, skipped, seeds
        std::unordered_set<std::string> recordings;
        void add(const VectorIndex& ix, size_t i);
    };

    // One pick: best candidates by `scores` that pass the filters, sampled. Returns SIZE_MAX if none.
    size_t pick(const std::vector<float>& scores, const History& h, const TrackFilter& filter);

    const PlaylistParams& params() const { return p_; }
    const VectorIndex& index() const { return ix_; }

private:
    std::vector<size_t> select(const std::vector<std::vector<float>>& score_sets, History h, const TrackFilter& f);
    std::vector<size_t> chain_order(std::vector<size_t> picks, size_t first) const;
    const VectorIndex& ix_;
    PlaylistParams p_;
    std::mt19937_64 rng_;
};

// CLAP Radio: keeps an anchor that follows what plays, pulled back to the seed.
class Radio {
public:
    Radio(PlaylistEngine& engine, size_t seed, TrackFilter filter = {});
    std::vector<size_t> next(int n);  // pick n more tracks, updating the anchor after each
    void skipped(size_t i);           // push the anchor away; the track is blocked for the session
    const std::vector<size_t>& played() const { return h_.picks; }

private:
    void move_anchor(const std::vector<float>& x, double toward);
    PlaylistEngine& e_;
    TrackFilter filter_;
    std::vector<float> seed_, anchor_;
    PlaylistEngine::History h_;
};

}  // namespace clap
