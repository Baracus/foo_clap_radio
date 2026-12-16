// clap-radio-cli. Commands:
//   analyse --db <file> (--folder <dir> | --list <tsv>)    analyse new/changed tracks into the database (resumable)
//   similar <file> [<file> ...] --db <file> [--n 20]       radio from one track, "like these" from several
//   prompt "<text>" --db <file> [--n 20]                   playlist from a description
//     options: --adventurousness 0..1, --rng <seed>, --m3u <out.m3u8>, --models <dir>
// Phase 0 tools:
//   info    --models <dir>                         DLLs actually loaded, versions, model inputs/outputs
//   parity  --models <dir> --fixtures <dir>        front end, tokenizer and encoders against the golden fixtures
//   bench   --models <dir> --fixtures <dir>        audio encoder throughput, CPU vs DirectML, by batch size
//   embed   --models <dir> --list <tsv> --out <f>  4 clips per track (FLAC/MP3/WAV) -> raw embeddings for evaluation
// Common: --ep cpu|dml (default dml), --runtime <dir> (default <exe dir>\ort)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <thread>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>

#include <nlohmann/json.hpp>

#include "../core/audio_io.h"
#include "../core/frontend.h"
#include "../core/inference.h"
#include "../core/tokenizer.h"
#include "../core/index.h"
#include "../core/model.h"
#include "../core/pipeline.h"
#include "../core/playlist.h"
#include "../core/store.h"
#include "../core/vecmath.h"

namespace fs = std::filesystem;
using namespace clap;
using Clock = std::chrono::steady_clock;

namespace {

std::map<std::string, std::string> g_opt;
std::vector<std::string> g_pos;
std::string opt(const std::string& k, const std::string& def = "") {
    auto it = g_opt.find(k);
    return it == g_opt.end() ? def : it->second;
}
fs::path exe_dir() {
    wchar_t b[MAX_PATH * 2];
    GetModuleFileNameW(nullptr, b, DWORD(std::size(b)));
    return fs::path(b).parent_path();
}
std::string narrow(const std::wstring& w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
fs::path u8path(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), int(s.size()), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), int(s.size()), w.data(), n);
    return win_long_path(fs::path(w));
}
template <class T>
std::vector<T> read_raw(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::vector<T> v(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T));
    return v;
}
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

Provider provider() { return opt("ep", "dml") == "cpu" ? Provider::Cpu : Provider::DirectML; }
const char* pname(Provider p) { return p == Provider::Cpu ? "CPU" : "DirectML"; }

struct Runtime {
    RuntimeInfo info;
    std::unique_ptr<Ort::Env> env;
};
Runtime start_runtime(bool verbose = true) {
    fs::path rt = opt("runtime").empty() ? exe_dir() / "ort" : u8path(opt("runtime"));
    Runtime r;
    r.info = init_runtime(rt, rt, true);
    r.env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "clap-radio");
    if (verbose) {
        std::cout << "ONNX Runtime " << r.info.ort_version << " (file " << r.info.ort_file_version << ")\n  "
                  << narrow(r.info.ort_path) << "\nDirectML file " << r.info.dml_file_version << "\n  "
                  << narrow(r.info.dml_path) << "\n";
    }
    return r;
}
void print_loaded_modules() {
    for (auto name : {L"onnxruntime.dll", L"DirectML.dll", L"onnxruntime_providers_shared.dll"}) {
        auto paths = loaded_module_paths(name);
        std::cout << "loaded " << narrow(name) << ":";
        if (paths.empty()) std::cout << " (none)";
        for (auto& p : paths) {
            bool sys = _wcsnicmp(p.c_str(), L"C:\\Windows", 10) == 0;
            std::cout << "\n  " << narrow(p) << (sys ? "   <-- SYSTEM COPY" : "");
        }
        std::cout << "\n";
    }
}

int cmd_info() {
    auto rt = start_runtime();
    fs::path m = u8path(opt("models"));
    AudioEncoder a(*rt.env, m / "audio_encoder.onnx", provider());
    std::cout << "audio_encoder.onnx on " << pname(provider()) << "\n" << a.describe();
    TextEncoder t(*rt.env, m / "text_encoder.onnx", Provider::Cpu);
    std::cout << "text_encoder.onnx on CPU\n" << t.describe();
    print_loaded_modules();
    return 0;
}

std::vector<float> load_wav_mono(const fs::path& p, unsigned* rate) {
    auto a = decode_range(p, 0, 0);
    if (rate) *rate = a.sample_rate;
    auto m = downmix(a);
    return std::vector<float>(m.begin(), m.end());
}

int cmd_parity() {
    auto rt = start_runtime();
    fs::path m = u8path(opt("models")), fx = u8path(opt("fixtures"));
    nlohmann::json man = nlohmann::json::parse(std::ifstream(fx / "manifest.json"));
    auto cfg = FrontEndConfig::load(m / "preprocessor_config.json");
    ClapFrontEnd fe(cfg);
    const int T = cfg.num_frames(), F = cfg.feature_size;
    std::cout << "front end: sr " << cfg.sampling_rate << ", n_fft " << cfg.n_fft << ", hop " << cfg.hop_length
              << ", mels " << F << " (" << cfg.frequency_min << "-" << cfg.frequency_max << " Hz), frames " << T
              << "\n";

    AudioEncoder cpu(*rt.env, m / "audio_encoder.onnx", Provider::Cpu);
    std::unique_ptr<AudioEncoder> dml;
    if (opt("ep", "dml") == "dml") dml = std::make_unique<AudioEncoder>(*rt.env, m / "audio_encoder.onnx", Provider::DirectML);
    const int64_t D = cpu.dim();

    double worst_mel = 0, worst_cos_cpu = 1, worst_cos_dml = 1, worst_cos_e2e = 1, worst_cos_refmel = 1;
    std::printf("\n%-7s %-10s %-10s %-10s %-11s %-11s %-11s %-11s\n", "clip", "mel maxabs", "mel meanabs", "",
                "1-cos refmel", "1-cos CPU", "1-cos DML", "1-cos e2e");
    for (auto& c : man["clips"]) {
        const std::string name = c["name"];
        unsigned sr = 0;
        auto wav = load_wav_mono(fx / (name + ".wav"), &sr);
        if (int(sr) != cfg.sampling_rate) throw std::runtime_error("fixture rate mismatch");
        auto mel = fe.compute(wav);
        auto ref_mel = read_raw<float>(fx / (name + ".mel.f32"));
        auto ref_emb = read_raw<float>(fx / (name + ".emb.f32"));
        double mx = 0, mean = 0;
        for (size_t i = 0; i < mel.size(); ++i) {
            double d = std::abs(double(mel[i]) - ref_mel[i]);
            mx = std::max(mx, d);
            mean += d;
        }
        mean /= mel.size();
        auto e_ref = cpu.run(ref_mel.data(), 1, T, F);
        auto e_cpu = cpu.run(mel.data(), 1, T, F);
        double c_ref = cosine(e_ref.data(), ref_emb.data(), D), c_cpu = cosine(e_cpu.data(), ref_emb.data(), D);
        double c_dml = NAN, c_e2e = NAN;
        if (dml) c_dml = cosine(dml->run(mel.data(), 1, T, F).data(), ref_emb.data(), D);
        if (c.value("origin", "") == "library") {
            // end to end: native-rate multichannel source -> downmix -> r8brain -> front end -> encoder
            auto a = decode_range(fx / (name + "_src.wav"), 0, 0);
            auto y = resample(downmix(a), a.sample_rate, cfg.sampling_rate);
            size_t off = size_t(std::llround(double(c["src_offset_s"]) * cfg.sampling_rate));
            std::vector<float> clip(y.begin() + off, y.begin() + off + cfg.nb_max_samples);
            auto mel2 = fe.compute(clip);
            c_e2e = cosine(cpu.run(mel2.data(), 1, T, F).data(), ref_emb.data(), D);
            worst_cos_e2e = std::min(worst_cos_e2e, c_e2e);
        }
        worst_mel = std::max(worst_mel, mx);
        worst_cos_refmel = std::min(worst_cos_refmel, c_ref);
        worst_cos_cpu = std::min(worst_cos_cpu, c_cpu);
        if (dml) worst_cos_dml = std::min(worst_cos_dml, c_dml);
        std::printf("%-7s %-10.2e %-10.2e %-10s %-11.2e %-11.2e %-11.2e %-11.2e\n", name.c_str(), mx, mean, "",
                    1 - c_ref, 1 - c_cpu, 1 - c_dml, 1 - c_e2e);
    }

    {  // negative control: clip00 mel vs clip01 reference must differ
        auto a = read_raw<float>(fx / "clip00.mel.f32"), b = read_raw<float>(fx / "clip01.mel.f32");
        auto ea = cpu.run(a.data(), 1, T, F), eb = read_raw<float>(fx / "clip01.emb.f32");
        std::printf("negative control: cos(clip00 emb, clip01 ref emb) = %.4f\n", cosine(ea.data(), eb.data(), D));
    }
    BpeTokenizer tok(m / "vocab.json", m / "merges.txt", man.value("tokenizer_max_length", 512));
    TextEncoder text(*rt.env, m / "text_encoder.onnx", Provider::Cpu);
    int tok_ok = 0, n_prompts = 0;
    double worst_text = 1;
    for (auto& p : man["prompts"]) {
        ++n_prompts;
        auto ids = tok.encode(p["text"].get<std::string>());
        auto ref_ids = p["ids"].get<std::vector<int64_t>>();
        bool same = ids == ref_ids;
        tok_ok += same;
        if (!same) {
            std::cout << "TOKEN MISMATCH " << p["name"] << " " << p["text"] << "\n  got:";
            for (auto i : ids) std::cout << " " << i;
            std::cout << "\n  ref:";
            for (auto i : ref_ids) std::cout << " " << i;
            std::cout << "\n";
        }
        auto emb = text.run(ids);
        auto ref = read_raw<float>(fx / (p["name"].get<std::string>() + ".emb.f32"));
        worst_text = std::min(worst_text, cosine(emb.data(), ref.data(), emb.size()));
    }
    std::printf("\nSUMMARY\n  mel max abs diff (dB)            %.3e\n", worst_mel);
    std::printf("  audio cos, reference mel (ORT)   %.7f\n", worst_cos_refmel);
    std::printf("  audio cos, C++ mel, CPU          %.7f\n", worst_cos_cpu);
    if (dml) std::printf("  audio cos, C++ mel, DirectML     %.7f\n", worst_cos_dml);
    std::printf("  audio cos, end to end (r8brain)  %.7f\n", worst_cos_e2e);
    std::printf("  tokens identical                 %d / %d\n", tok_ok, n_prompts);
    std::printf("  text cos (CPU)                   %.7f\n", worst_text);
    print_loaded_modules();
    return 0;
}

int cmd_bench() {
    auto rt = start_runtime();
    fs::path m = u8path(opt("models")), fx = u8path(opt("fixtures"));
    auto cfg = FrontEndConfig::load(m / "preprocessor_config.json");
    ClapFrontEnd fe(cfg);
    const int T = cfg.num_frames(), F = cfg.feature_size;
    auto mel1 = read_raw<float>(fx / "clip00.mel.f32");
    {
        auto wav = load_wav_mono(fx / "clip00.wav", nullptr);
        auto t0 = Clock::now();
        for (int i = 0; i < 20; ++i) fe.compute(wav);
        std::printf("front end (1 thread): %.1f ms per 10 s clip\n", secs(t0) / 20 * 1000);
    }
    const int iters_s = std::stoi(opt("seconds", "10"));
    for (Provider p : {Provider::DirectML, Provider::Cpu}) {
        if (opt("ep", "both") != "both" && provider() != p) continue;
        AudioEncoder enc(*rt.env, m / "audio_encoder.onnx", p);
        for (int b : {1, 4, 8, 16, 32}) {
            if (p == Provider::Cpu && b > 8) continue;
            std::vector<float> mel(size_t(b) * T * F);
            for (int i = 0; i < b; ++i) std::copy(mel1.begin(), mel1.end(), mel.begin() + size_t(i) * T * F);
            enc.run(mel.data(), b, T, F);  // warm-up
            enc.run(mel.data(), b, T, F);
            int clips = 0;
            auto t0 = Clock::now();
            while (secs(t0) < (p == Provider::Cpu ? iters_s / 2.0 : iters_s / 4.0)) {
                enc.run(mel.data(), b, T, F);
                clips += b;
            }
            double s = secs(t0);
            std::printf("%-8s batch %2d: %7.1f clips/s  (%6.1f ms per batch)\n", pname(p), b, clips / s,
                        s / (clips / b) * 1000);
        }
    }
    return 0;
}

// embed: list file is UTF-8 TSV with a header; first column = path. Writes <out>.f32 [n][clips][dim] (not normalised)
// and <out>.ok.txt (1/0 per line). Decoding runs on a thread pool, inference on this thread.
int cmd_embed() {
    auto rt = start_runtime();
    fs::path m = u8path(opt("models"));
    auto cfg = FrontEndConfig::load(m / "preprocessor_config.json");
    ClapFrontEnd fe(cfg);
    const int T = cfg.num_frames(), F = cfg.feature_size, K = std::stoi(opt("clips", "4"));
    const int batch_tracks = std::stoi(opt("batch-tracks", "4"));
    AudioEncoder enc(*rt.env, m / "audio_encoder.onnx", provider());
    const int64_t D = enc.dim();

    std::vector<std::string> paths;
    {
        std::ifstream f(u8path(opt("list")), std::ios::binary);
        std::string line;
        std::getline(f, line);  // header
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) paths.push_back(line.substr(0, line.find('\t')));
        }
    }
    const size_t n = paths.size();
    std::vector<float> out(n * K * D, 0.0f);
    std::vector<char> ok(n, 0);

    struct Item {
        size_t idx;
        std::vector<float> mels;  // K * T * F
    };
    std::mutex mu;
    std::condition_variable cv_items, cv_space;
    std::deque<Item> q;
    std::atomic<size_t> next{0};
    std::atomic<int> workers_left;
    const int nthreads = std::stoi(opt("threads", std::to_string(std::max(2u, std::thread::hardware_concurrency() / 2))));
    workers_left = nthreads;
    double decode_busy = 0;
    std::vector<std::thread> pool;
    auto t_start = Clock::now();
    for (int w = 0; w < nthreads; ++w)
        pool.emplace_back([&] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            for (;;) {
                size_t i = next++;
                if (i >= n) break;
                Item it{i, {}};
                auto t0 = Clock::now();
                try {
                    auto clips = extract_clips(u8path(paths[i]), K, cfg.nb_max_samples / double(cfg.sampling_rate),
                                               cfg.sampling_rate);
                    while (int(clips.size()) < K) clips.push_back(clips.back());  // short track: same clip
                    it.mels.resize(size_t(K) * T * F);
                    for (int k = 0; k < K; ++k)
                        fe.compute(clips[k].data(), clips[k].size(), it.mels.data() + size_t(k) * T * F);
                } catch (const std::exception& e) {
                    std::lock_guard l(mu);
                    std::cerr << "decode failed: " << paths[i] << ": " << e.what() << "\n";
                    it.mels.clear();
                }
                std::unique_lock l(mu);
                decode_busy += secs(t0);
                cv_space.wait(l, [&] { return q.size() < 64; });
                q.push_back(std::move(it));
                cv_items.notify_one();
            }
            std::lock_guard l(mu);
            --workers_left;
            cv_items.notify_one();
        });

    size_t done = 0;
    double infer_s = 0;
    std::vector<float> batch;
    std::vector<size_t> batch_idx;
    auto flush = [&] {
        if (batch_idx.empty()) return;
        auto t0 = Clock::now();
        auto e = enc.run(batch.data(), int64_t(batch_idx.size()) * K, T, F);
        infer_s += secs(t0);
        for (size_t b = 0; b < batch_idx.size(); ++b) {
            std::copy(e.begin() + b * K * D, e.begin() + (b + 1) * K * D, out.begin() + batch_idx[b] * K * D);
            ok[batch_idx[b]] = 1;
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
        ++done;
        if (!it.mels.empty()) {
            batch.insert(batch.end(), it.mels.begin(), it.mels.end());
            batch_idx.push_back(it.idx);
            if (int(batch_idx.size()) >= batch_tracks) flush();
        }
        if (done % 50 == 0)
            std::printf("%zu / %zu tracks, %.1f tracks/s\n", done, n, done / secs(t_start)), std::fflush(stdout);
    }
    flush();
    for (auto& t : pool) t.join();
    const double wall = secs(t_start);
    {
        std::ofstream f(u8path(opt("out")) += ".f32", std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
        std::ofstream o(u8path(opt("out")) += ".ok.txt");
        for (char c : ok) o << int(c) << "\n";
    }
    size_t good = std::count(ok.begin(), ok.end(), 1);
    std::printf("embedded %zu / %zu tracks (%d clips each, dim %lld) on %s in %.1f s: %.2f tracks/s wall; "
                "inference busy %.1f s, decode+front end %.1f thread-s on %d threads\n",
                good, n, K, (long long)D, pname(provider()), wall, good / wall, infer_s, decode_busy, nthreads);
    return 0;
}

// ---------------------------------------------------------------------------------------------- Phase 1 commands

std::atomic<bool> g_cancel{false};
BOOL WINAPI on_ctrl(DWORD) {
    g_cancel = true;
    return TRUE;
}

fs::path models_dir() { return u8path(opt("models", "models\\larger_clap_music_and_speech")); }
fs::path db_path() { return u8path(opt("db", "work\\clap_radio.db")); }
std::string abs_u8(const fs::path& p) {
    std::error_code ec;
    auto a = fs::weakly_canonical(fs::absolute(p), ec);
    std::wstring w = (ec ? fs::absolute(p) : a).wstring();
    if (w.rfind(L"\\\\?\\UNC\\", 0) == 0) w = L"\\\\" + w.substr(8);
    else if (w.rfind(L"\\\\?\\", 0) == 0) w = w.substr(4);
    return narrow(w);
}

struct Job {
    fs::path p;
    std::string path;
    int64_t size = 0, mtime = 0;
    double duration = 0;
    std::string artist, album, title;
};

Job make_job(const fs::path& p) {
    Job j;
    j.p = p;
    j.path = abs_u8(p);
    j.size = int64_t(fs::file_size(p));
    j.mtime = int64_t(fs::last_write_time(p).time_since_epoch().count());
    // spike metadata: Artist/Album/File layout (foobar's tags replace this in the component)
    j.title = narrow(p.stem().wstring());
    j.album = narrow(p.parent_path().filename().wstring());
    j.artist = narrow(p.parent_path().parent_path().filename().wstring());
    return j;
}

bool audio_ext(const fs::path& p) {
    auto e = p.extension().wstring();
    std::transform(e.begin(), e.end(), e.begin(), ::towlower);
    return e == L".flac" || e == L".mp3" || e == L".wav";
}

std::vector<Job> list_jobs() {
    std::vector<Job> jobs;
    if (!opt("list").empty()) {
        std::ifstream f(u8path(opt("list")), std::ios::binary);
        std::string line;
        std::getline(f, line);
        std::vector<std::string> head;
        for (size_t a = 0, b; a <= line.size(); a = b + 1) {
            b = line.find('\t', a);
            if (b == std::string::npos) b = line.size();
            std::string h = line.substr(a, b - a);
            if (!h.empty() && h.back() == '\r') h.pop_back();
            head.push_back(h);
        }
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::map<std::string, std::string> row;
            size_t col = 0;
            for (size_t a = 0, b; a <= line.size() && col < head.size(); a = b + 1, ++col) {
                b = line.find('\t', a);
                if (b == std::string::npos) b = line.size();
                row[head[col]] = line.substr(a, b - a);
            }
            fs::path p = u8path(row["path"]);
            if (!fs::exists(p)) continue;
            Job j = make_job(p);
            auto aa = row["albumartist"].empty() ? row["artist"] : row["albumartist"];
            if (!aa.empty()) j.artist = aa;
            if (!row["album"].empty()) j.album = row["album"];
            if (!row["title"].empty()) j.title = row["title"];
            jobs.push_back(std::move(j));
        }
    } else if (!opt("folder").empty()) {
        for (auto& e : fs::recursive_directory_iterator(u8path(opt("folder")),
                                                        fs::directory_options::skip_permission_denied))
            if (e.is_regular_file() && audio_ext(e.path())) jobs.push_back(make_job(e.path()));
    } else {
        throw std::runtime_error("give --folder <dir> or --list <tsv>");
    }
    return jobs;
}

int cmd_analyse() {
    auto rt = start_runtime(false);
    ClapModel model(*rt.env, models_dir(), provider());
    std::printf("model %s on %s%s\n", model.model_id().c_str(), pname(model.provider()),
                model.fallback_reason().empty() ? "" : (" (DirectML failed: " + model.fallback_reason() + ")").c_str());
    fs::create_directories(db_path().parent_path().empty() ? fs::path(".") : db_path().parent_path());
    Store store(db_path());
    auto all = list_jobs();
    std::vector<Job> jobs;
    for (auto& j : all)
        if (store.needs_analysis(j.path, 0, j.size, j.mtime, model.model_id(), ClapFrontEnd::kVersion))
            jobs.push_back(std::move(j));
    std::printf("%zu files found, %zu to analyse (others up to date)\n", all.size(), jobs.size());
    if (jobs.empty()) return 0;

    SetConsoleCtrlHandler(on_ctrl, TRUE);
    const auto& cfg = model.frontend().config();
    PipelineOptions po;
    po.decode_threads = std::stoi(opt("threads", "10"));
    po.batch_tracks = std::stoi(opt("batch-tracks", "8"));
    AnalysisPipeline pipe(model, po);
    size_t written = 0, since_commit = 0, failed = 0;
    auto t0 = Clock::now();
    store.begin();
    auto stats = pipe.run(
        jobs.size(),
        [&](size_t i) {
            jobs[i].duration = file_duration(jobs[i].p);
            return extract_clips(jobs[i].p, po.clips_per_track, cfg.nb_max_samples / double(cfg.sampling_rate),
                                 cfg.sampling_rate);
        },
        [&](size_t i, const float* v, int k, int d, const std::string& err) {
            const Job& j = jobs[i];
            TrackRecord r;
            r.path = j.path;
            r.size = j.size;
            r.mtime = j.mtime;
            r.duration = j.duration;
            r.artist = j.artist;
            r.album = j.album;
            r.title = j.title;
            r.model_id = model.model_id();
            r.frontend_version = ClapFrontEnd::kVersion;
            if (v) {
                r.status = TrackRecord::Ok;
                r.clips = k;
                r.dim = d;
                r.vectors.resize(size_t(k) * d);
                to_half(v, r.vectors.data(), r.vectors.size());
            } else {
                r.status = TrackRecord::Failed;
                r.error = err;
                ++failed;
                std::fprintf(stderr, "failed: %s: %s\n", j.path.c_str(), err.c_str());
            }
            store.put(r);
            ++written;
            if (++since_commit >= 64) {  // resumable: at most 64 results lost on a crash
                store.commit();
                store.begin();
                since_commit = 0;
            }
            if (written % 100 == 0)
                std::printf("%zu / %zu  (%.1f tracks/s)\n", written, jobs.size(), written / secs(t0)), std::fflush(stdout);
        },
        &g_cancel);
    store.commit();
    std::printf("%s: %zu analysed, %zu failed in %.1f s (%.2f tracks/s; inference %.1f s, decode %.1f thread-s)\n",
                g_cancel ? "cancelled" : "done", stats.ok, stats.failed, stats.wall_s,
                (stats.ok + stats.failed) / std::max(stats.wall_s, 1e-9), stats.inference_s, stats.decode_thread_s);
    std::printf("database: %lld ok, %lld failed\n", (long long)store.count(TrackRecord::Ok),
                (long long)store.count(TrackRecord::Failed));
    return g_cancel ? 3 : 0;
}

struct Library {
    std::vector<TrackRecord> rows;
    VectorIndex index;
};
Library load_library(const ClapModel& model) {
    Library lib;
    Store store(db_path());
    lib.rows = store.load(model.model_id(), ClapFrontEnd::kVersion);
    lib.index.build(lib.rows);
    if (!lib.index.size()) throw std::runtime_error("no analysed tracks for " + model.model_id() + " in " + db_path().string());
    return lib;
}

PlaylistParams params() {
    PlaylistParams p;
    p.length = std::stoi(opt("n", "20"));
    p.adventurousness = std::stod(opt("adventurousness", "0.5"));
    return p;
}

void print_playlist(const VectorIndex& ix, const std::vector<size_t>& list, const std::vector<float>* scores) {
    std::vector<std::string> lines;
    for (size_t k = 0; k < list.size(); ++k) {
        const auto& t = ix.info(list[k]);
        char buf[64] = "";
        if (scores) std::snprintf(buf, sizeof buf, "  [%.3f]", (*scores)[list[k]]);
        std::printf("%2zu. %s - %s  (%s)%s\n", k + 1, t.artist.c_str(), t.title.c_str(), t.album.c_str(), buf);
    }
    if (!opt("m3u").empty()) {
        std::ofstream f(u8path(opt("m3u")), std::ios::binary);
        f << "#EXTM3U\n";
        for (size_t i : list) {
            const auto& t = ix.info(i);
            f << "#EXTINF:" << int(t.duration) << "," << t.artist << " - " << t.title << "\n" << t.path << "\n";
        }
        std::printf("wrote %s\n", opt("m3u").c_str());
    }
}

int cmd_similar() {
    if (g_pos.empty()) throw std::runtime_error("usage: similar <file> [<file> ...]");
    auto rt = start_runtime(false);
    auto t0 = Clock::now();
    ClapModel model(*rt.env, models_dir(), provider());
    auto lib = load_library(model);
    std::printf("%zu tracks loaded in %.2f s\n", lib.index.size(), secs(t0));
    const uint64_t seed = opt("rng").empty() ? std::random_device{}() : std::stoull(opt("rng"));
    PlaylistEngine eng(lib.index, params(), seed);

    std::vector<size_t> seeds;
    std::vector<fs::path> missing;
    for (auto& s : g_pos) {
        long i = lib.index.find(abs_u8(u8path(s)));
        if (i >= 0) seeds.push_back(size_t(i));
        else missing.push_back(u8path(s));
    }
    auto t1 = Clock::now();
    std::vector<size_t> list;
    std::vector<float> scores;
    if (seeds.size() == 1 && missing.empty()) {
        std::printf("radio from: %s - %s\n", lib.index.info(seeds[0]).artist.c_str(),
                    lib.index.info(seeds[0]).title.c_str());
        Radio radio(eng, seeds[0]);
        list = radio.next(eng.params().length);
        lib.index.score_tracks(lib.index.track_vector(seeds[0]).data(), scores);
    } else if (missing.empty()) {
        auto cl = eng.cluster_seeds(seeds);
        std::printf("like these: %zu seeds in %zu cluster(s)\n", seeds.size(), cl.size());
        list = eng.like_these(seeds);
    } else {
        // not in the database: analyse the first missing file now (not stored)
        const auto& cfg = model.frontend().config();
        auto clips = extract_clips(missing[0], 4, cfg.nb_max_samples / double(cfg.sampling_rate), cfg.sampling_rate);
        while (clips.size() < 4) clips.push_back(clips[0]);
        std::vector<float> mels(4 * size_t(cfg.num_frames()) * cfg.feature_size);
        for (size_t k = 0; k < 4; ++k)
            model.frontend().compute(clips[k].data(), clips[k].size(),
                                     mels.data() + k * size_t(cfg.num_frames()) * cfg.feature_size);
        auto e = model.embed_mels(mels.data(), 4);
        auto m = mean_of_clips(e.data(), 4, model.dim());
        std::printf("not in the database, analysed on the fly: %s\n", narrow(missing[0].wstring()).c_str());
        list = eng.like_vector(m);
        lib.index.score_tracks(lib.index.centre(m).data(), scores);
    }
    std::printf("playlist in %.1f ms\n", secs(t1) * 1000);
    print_playlist(lib.index, list, scores.empty() ? nullptr : &scores);
    return 0;
}

int cmd_prompt() {
    if (g_pos.empty()) throw std::runtime_error("usage: prompt \"<text>\"");
    std::string text;
    for (auto& s : g_pos) text += (text.empty() ? "" : " ") + s;
    auto rt = start_runtime(false);
    ClapModel model(*rt.env, models_dir(), Provider::Cpu);  // the audio encoder is not used here
    auto lib = load_library(model);
    auto t0 = Clock::now();
    auto q = model.embed_text(text);
    const double t_text = secs(t0);
    const uint64_t seed = opt("rng").empty() ? std::random_device{}() : std::stoull(opt("rng"));
    PlaylistEngine eng(lib.index, params(), seed);
    auto t1 = Clock::now();
    auto list = eng.from_text(q);
    std::vector<float> scores;
    lib.index.score_best_clip(q.data(), scores);
    std::printf("prompt \"%s\": text encoder %.0f ms (first use, includes loading), playlist %.1f ms\n", text.c_str(),
                t_text * 1000, secs(t1) * 1000);
    print_playlist(lib.index, list, &scores);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    if (argc < 2) {
        std::cerr << "usage: clap-radio-cli analyse|similar|prompt|info|parity|bench|embed [args] [--key value ...]\n";
        return 2;
    }
    // use the UTF-16 command line so non-ASCII paths survive
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    for (int i = 2; i < wargc; ++i) {
        std::string k = narrow(wargv[i]);
        if (k.rfind("--", 0) == 0 && i + 1 < wargc) g_opt[k.substr(2)] = narrow(wargv[++i]);
        else g_pos.push_back(k);
    }
    std::string cmd = argv[1];
    try {
        if (cmd == "info") return cmd_info();
        if (cmd == "parity") return cmd_parity();
        if (cmd == "bench") return cmd_bench();
        if (cmd == "embed") return cmd_embed();
        if (cmd == "analyse" || cmd == "analyze") return cmd_analyse();
        if (cmd == "similar") return cmd_similar();
        if (cmd == "prompt") return cmd_prompt();
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    std::cerr << "unknown command\n";
    return 2;
}
