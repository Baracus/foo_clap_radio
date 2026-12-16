#include "playlist.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace clap {

double PlaylistParams::temperature() const {
    const double a = std::clamp(adventurousness, 0.0, 1.0);
    return 0.05 * std::pow(20.0, a);  // 0.05 (near-greedy) .. 0.22 (middle) .. 1.0 (adventurous)
}

PlaylistEngine::PlaylistEngine(const VectorIndex& index, PlaylistParams p, uint64_t seed)
    : ix_(index), p_(p), rng_(seed) {}

void PlaylistEngine::History::add(const VectorIndex& ix, size_t i) {
    picks.push_back(i);
    blocked.insert(i);
    recordings.insert(ix.info(i).recording_key);
}

size_t PlaylistEngine::pick(const std::vector<float>& scores, const History& h, const TrackFilter& filter) {
    const size_t n = ix_.size();
    auto recent = [&](int gap, auto key) {
        std::unordered_set<std::string> s;
        for (size_t k = h.picks.size(), c = 0; k > 0 && c < size_t(std::max(gap, 0)); --k, ++c)
            s.insert(key(ix_.info(h.picks[k - 1])));
        return s;
    };
    const auto artists = recent(p_.artist_gap, [](const TrackInfo& t) { return t.artist_key; });
    const auto albums = recent(p_.album_gap, [](const TrackInfo& t) { return t.album_key; });

    std::vector<size_t> cand;
    for (int relax = 0; relax < 2 && cand.empty(); ++relax) {
        for (size_t i = 0; i < n; ++i) {
            if (h.blocked.count(i) || (filter && !filter(i))) continue;
            const auto& t = ix_.info(i);
            if (h.recordings.count(t.recording_key)) continue;
            if (!relax && (artists.count(t.artist_key) || albums.count(t.album_key))) continue;
            cand.push_back(i);
        }
    }
    if (cand.empty()) return SIZE_MAX;
    const size_t pool = std::min(cand.size(), size_t(std::max(p_.pool, 1)));
    std::partial_sort(cand.begin(), cand.begin() + pool, cand.end(),
                      [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    cand.resize(pool);

    // z-score the pool, then softmax with the temperature
    double mean = 0, var = 0;
    for (size_t i : cand) mean += scores[i];
    mean /= double(pool);
    for (size_t i : cand) var += (scores[i] - mean) * (scores[i] - mean);
    const double sd = std::sqrt(var / double(pool)) + 1e-9;
    const double T = p_.temperature();
    std::vector<double> w(pool);
    const double zmax = (scores[cand[0]] - mean) / sd;
    for (size_t k = 0; k < pool; ++k) w[k] = std::exp(((scores[cand[k]] - mean) / sd - zmax) / T);
    std::discrete_distribution<size_t> d(w.begin(), w.end());
    return cand[d(rng_)];
}

std::vector<size_t> PlaylistEngine::select(const std::vector<std::vector<float>>& sets, History h,
                                           const TrackFilter& f) {
    std::vector<size_t> out;
    for (int k = 0; k < p_.length; ++k) {
        size_t i = pick(sets[size_t(k) % sets.size()], h, f);
        if (i == SIZE_MAX) break;
        h.add(ix_, i);
        out.push_back(i);
    }
    return out;
}

std::vector<size_t> PlaylistEngine::chain_order(std::vector<size_t> rest, size_t first) const {
    std::vector<size_t> out;
    if (rest.empty()) return out;
    auto it = std::find(rest.begin(), rest.end(), first);
    if (it == rest.end()) it = rest.begin();
    out.push_back(*it);
    rest.erase(it);
    while (!rest.empty()) {
        const auto cur = ix_.track_vector(out.back());
        std::unordered_set<std::string> recent;
        for (size_t k = out.size(), c = 0; k > 0 && c < size_t(std::max(p_.artist_gap, 0)); --k, ++c)
            recent.insert(ix_.info(out[k - 1]).artist_key);
        long best = -1, best_any = -1;
        float bs = -3, bs_any = -3;
        for (size_t r = 0; r < rest.size(); ++r) {
            const auto v = ix_.track_vector(rest[r]);
            const float s = dot(cur.data(), v.data(), v.size());
            if (s > bs_any) { bs_any = s; best_any = long(r); }
            if (!recent.count(ix_.info(rest[r]).artist_key) && s > bs) { bs = s; best = long(r); }
        }
        const size_t r = size_t(best >= 0 ? best : best_any);
        out.push_back(rest[r]);
        rest.erase(rest.begin() + long(r));
    }
    return out;
}

std::vector<std::vector<size_t>> PlaylistEngine::cluster_seeds(const std::vector<size_t>& seeds) const {
    constexpr float kSpread = 0.25f, kJoin = 0.35f;
    constexpr size_t kMaxClusters = 4;
    if (seeds.size() <= 1) return {seeds};
    std::vector<std::vector<float>> v;
    for (size_t s : seeds) v.push_back(ix_.track_vector(s));
    double avg = 0;
    size_t pairs = 0;
    for (size_t a = 0; a < v.size(); ++a)
        for (size_t b = a + 1; b < v.size(); ++b, ++pairs) avg += dot(v[a].data(), v[b].data(), v[a].size());
    if (avg / double(pairs) >= kSpread) return {seeds};
    std::vector<std::vector<size_t>> cl;
    std::vector<std::vector<float>> cen;
    for (size_t k = 0; k < seeds.size(); ++k) {
        long best = -1;
        float bs = -2;
        for (size_t c = 0; c < cen.size(); ++c) {
            float s = dot(cen[c].data(), v[k].data(), v[k].size());
            if (s > bs) { bs = s; best = long(c); }
        }
        if (best < 0 || (bs < kJoin && cl.size() < kMaxClusters)) {
            cl.push_back({seeds[k]});
            cen.push_back(v[k]);
        } else {
            cl[size_t(best)].push_back(seeds[k]);
            auto& c = cen[size_t(best)];
            std::fill(c.begin(), c.end(), 0.0f);
            for (size_t s : cl[size_t(best)]) {
                auto t = ix_.track_vector(s);
                for (size_t j = 0; j < c.size(); ++j) c[j] += t[j];
            }
            normalize(c.data(), c.size());
        }
    }
    return cl;
}

std::vector<size_t> PlaylistEngine::like_these(const std::vector<size_t>& seeds, const TrackFilter& filter) {
    History h;
    for (size_t s : seeds) {
        h.blocked.insert(s);
        h.recordings.insert(ix_.info(s).recording_key);
    }
    std::vector<std::vector<float>> sets;
    for (auto& c : cluster_seeds(seeds)) {
        std::vector<float> q(size_t(ix_.dim()), 0.0f);
        for (size_t s : c) {
            auto t = ix_.track_vector(s);
            for (size_t j = 0; j < q.size(); ++j) q[j] += t[j];
        }
        normalize(q.data(), q.size());
        sets.emplace_back();
        ix_.score_tracks(q.data(), sets.back());
    }
    auto picks = select(sets, h, filter);
    // Spread-out seeds: keep the alternation between the cluster centroids. A nearest-neighbour chain would
    // regroup the picks into one block per cluster.
    if (picks.empty() || sets.size() > 1) return picks;
    size_t best = picks[0];
    for (size_t i : picks)
        for (auto& s : sets)
            if (s[i] > s[best]) best = i;
    return chain_order(picks, best);
}

std::vector<size_t> PlaylistEngine::like_vector(const std::vector<float>& m, const TrackFilter& filter) {
    auto q = ix_.centre(m);
    std::vector<std::vector<float>> sets(1);
    ix_.score_tracks(q.data(), sets[0]);
    auto picks = select(sets, {}, filter);
    if (picks.empty()) return picks;
    size_t best = *std::max_element(picks.begin(), picks.end(), [&](size_t a, size_t b) { return sets[0][a] < sets[0][b]; });
    return chain_order(picks, best);
}

std::vector<size_t> PlaylistEngine::from_text(const std::vector<float>& t, const TrackFilter& filter) {
    std::vector<std::vector<float>> sets(1);
    ix_.score_best_clip(t.data(), sets[0]);
    auto picks = select(sets, {}, filter);
    if (picks.empty()) return picks;
    size_t best = *std::max_element(picks.begin(), picks.end(), [&](size_t a, size_t b) { return sets[0][a] < sets[0][b]; });
    return chain_order(picks, best);
}

Radio::Radio(PlaylistEngine& e, size_t seed, TrackFilter filter) : e_(e), filter_(std::move(filter)) {
    seed_ = e_.index().track_vector(seed);
    anchor_ = seed_;
    h_.add(e_.index(), seed);
}

void Radio::move_anchor(const std::vector<float>& x, double toward) {
    const auto& p = e_.params();
    for (size_t j = 0; j < anchor_.size(); ++j) {
        if (toward > 0)
            anchor_[j] = float((1 - p.alpha) * anchor_[j] + p.alpha * x[j] + p.beta * seed_[j]);
        else
            anchor_[j] = float(anchor_[j] - p.gamma * x[j]);
    }
    normalize(anchor_.data(), anchor_.size());
}

std::vector<size_t> Radio::next(int n) {
    std::vector<size_t> out;
    std::vector<float> scores;
    for (int k = 0; k < n; ++k) {
        e_.index().score_tracks(anchor_.data(), scores);
        size_t i = e_.pick(scores, h_, filter_);
        if (i == SIZE_MAX) break;
        h_.add(e_.index(), i);
        move_anchor(e_.index().track_vector(i), 1);
        out.push_back(i);
    }
    return out;
}

void Radio::skipped(size_t i) {
    h_.blocked.insert(i);
    move_anchor(e_.index().track_vector(i), -1);
}

}  // namespace clap
