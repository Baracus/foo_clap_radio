#pragma once
// Analysis store: one SQLite database in the profile folder. Music files are never touched.
// A row is keyed by (path, subsong); size + mtime detect changes; model_id + frontend_version detect stale vectors.
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct sqlite3;
struct sqlite3_stmt;

namespace clap {

struct TrackRecord {
    int64_t id = 0;
    std::string path;  // UTF-8
    int subsong = 0;
    int64_t size = 0, mtime = 0;
    double duration = 0;
    std::string artist, album, title;
    std::string model_id;
    int frontend_version = 0;
    enum Status { Ok = 1, Failed = 2 } status = Ok;
    std::string error;
    int clips = 0, dim = 0;
    std::vector<uint16_t> vectors;  // fp16 [clips][dim], L2-normalised clip embeddings, not centred
};

class Store {
public:
    explicit Store(const std::filesystem::path& db);
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // True when (path, subsong) has no current result for this file state, model and front end.
    // A failed row for the same file state counts as current (not retried until the file changes).
    bool needs_analysis(const std::string& path, int subsong, int64_t size, int64_t mtime,
                        const std::string& model_id, int frontend_version);
    void put(const TrackRecord& r);  // insert or replace
    void remove(const std::string& path, int subsong);
    std::vector<TrackRecord> load(const std::string& model_id, int frontend_version, bool with_vectors = true);
    int64_t count(TrackRecord::Status s);

    void begin();
    void commit();

    static constexpr int kSchemaVersion = 1;

private:
    void exec(const char* sql);
    sqlite3* db_ = nullptr;
    sqlite3_stmt* q_needs_ = nullptr;
    sqlite3_stmt* q_put_ = nullptr;
    sqlite3_stmt* q_remove_ = nullptr;
};

}  // namespace clap
