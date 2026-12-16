#include "store.h"

#include <sqlite3.h>
#include <stdexcept>

namespace clap {

namespace {
void check(int rc, sqlite3* db, const char* what) {
    if (rc != SQLITE_OK && rc != SQLITE_DONE && rc != SQLITE_ROW)
        throw std::runtime_error(std::string("sqlite ") + what + ": " + sqlite3_errmsg(db));
}
std::string col_text(sqlite3_stmt* s, int i) {
    auto p = reinterpret_cast<const char*>(sqlite3_column_text(s, i));
    return p ? p : "";
}
}  // namespace

Store::Store(const std::filesystem::path& p) {
    const std::string u8 = reinterpret_cast<const char*>(p.u8string().c_str());
    if (sqlite3_open_v2(u8.c_str(), &db_, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX,
                        nullptr) != SQLITE_OK) {
        std::string e = db_ ? sqlite3_errmsg(db_) : "out of memory";
        sqlite3_close(db_);
        throw std::runtime_error("cannot open database: " + e);
    }
    sqlite3_busy_timeout(db_, 5000);
    exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;");
    exec("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);");
    exec("CREATE TABLE IF NOT EXISTS tracks("
         " id INTEGER PRIMARY KEY,"
         " path TEXT NOT NULL, subsong INTEGER NOT NULL DEFAULT 0,"
         " size INTEGER NOT NULL, mtime INTEGER NOT NULL, duration REAL,"
         " artist TEXT, album TEXT, title TEXT,"
         " model_id TEXT NOT NULL, frontend_version INTEGER NOT NULL,"
         " status INTEGER NOT NULL, error TEXT,"
         " clips INTEGER NOT NULL DEFAULT 0, dim INTEGER NOT NULL DEFAULT 0, vectors BLOB,"
         " analysed_at INTEGER NOT NULL DEFAULT (unixepoch()),"
         " UNIQUE(path, subsong));");
    exec(("INSERT OR IGNORE INTO meta VALUES('schema_version','" + std::to_string(kSchemaVersion) + "');").c_str());
    check(sqlite3_prepare_v2(db_,
                             "SELECT size, mtime, model_id, frontend_version FROM tracks WHERE path=?1 AND subsong=?2",
                             -1, &q_needs_, nullptr),
          db_, "prepare");
    check(sqlite3_prepare_v2(db_,
                             "INSERT INTO tracks(path,subsong,size,mtime,duration,artist,album,title,model_id,"
                             "frontend_version,status,error,clips,dim,vectors) "
                             "VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15) "
                             "ON CONFLICT(path,subsong) DO UPDATE SET size=excluded.size, mtime=excluded.mtime,"
                             " duration=excluded.duration, artist=excluded.artist, album=excluded.album,"
                             " title=excluded.title, model_id=excluded.model_id,"
                             " frontend_version=excluded.frontend_version, status=excluded.status,"
                             " error=excluded.error, clips=excluded.clips, dim=excluded.dim,"
                             " vectors=excluded.vectors, analysed_at=unixepoch()",
                             -1, &q_put_, nullptr),
          db_, "prepare");
    check(sqlite3_prepare_v2(db_, "DELETE FROM tracks WHERE path=?1 AND subsong=?2", -1, &q_remove_, nullptr), db_,
          "prepare");
}

Store::~Store() {
    sqlite3_finalize(q_needs_);
    sqlite3_finalize(q_put_);
    sqlite3_finalize(q_remove_);
    sqlite3_close(db_);
}

void Store::exec(const char* sql) {
    char* err = nullptr;
    if (sqlite3_exec(db_, sql, nullptr, nullptr, &err) != SQLITE_OK) {
        std::string e = err ? err : "?";
        sqlite3_free(err);
        throw std::runtime_error("sqlite: " + e);
    }
}

void Store::begin() { exec("BEGIN IMMEDIATE"); }
void Store::commit() { exec("COMMIT"); }

bool Store::needs_analysis(const std::string& path, int subsong, int64_t size, int64_t mtime,
                           const std::string& model_id, int frontend_version) {
    sqlite3_reset(q_needs_);
    sqlite3_bind_text(q_needs_, 1, path.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(q_needs_, 2, subsong);
    bool needs = true;
    if (sqlite3_step(q_needs_) == SQLITE_ROW) {
        needs = sqlite3_column_int64(q_needs_, 0) != size || sqlite3_column_int64(q_needs_, 1) != mtime ||
                col_text(q_needs_, 2) != model_id || sqlite3_column_int(q_needs_, 3) != frontend_version;
    }
    sqlite3_reset(q_needs_);
    return needs;
}

void Store::put(const TrackRecord& r) {
    auto s = q_put_;
    sqlite3_reset(s);
    sqlite3_bind_text(s, 1, r.path.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(s, 2, r.subsong);
    sqlite3_bind_int64(s, 3, r.size);
    sqlite3_bind_int64(s, 4, r.mtime);
    sqlite3_bind_double(s, 5, r.duration);
    sqlite3_bind_text(s, 6, r.artist.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s, 7, r.album.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s, 8, r.title.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(s, 9, r.model_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(s, 10, r.frontend_version);
    sqlite3_bind_int(s, 11, int(r.status));
    if (r.error.empty()) sqlite3_bind_null(s, 12);
    else sqlite3_bind_text(s, 12, r.error.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(s, 13, r.clips);
    sqlite3_bind_int(s, 14, r.dim);
    if (r.vectors.empty()) sqlite3_bind_null(s, 15);
    else sqlite3_bind_blob(s, 15, r.vectors.data(), int(r.vectors.size() * sizeof(uint16_t)), SQLITE_TRANSIENT);
    check(sqlite3_step(s), db_, "put");
    sqlite3_reset(s);
}

void Store::remove(const std::string& path, int subsong) {
    sqlite3_reset(q_remove_);
    sqlite3_bind_text(q_remove_, 1, path.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(q_remove_, 2, subsong);
    check(sqlite3_step(q_remove_), db_, "remove");
    sqlite3_reset(q_remove_);
}

std::vector<TrackRecord> Store::load(const std::string& model_id, int frontend_version, bool with_vectors) {
    sqlite3_stmt* s = nullptr;
    check(sqlite3_prepare_v2(db_,
                             "SELECT id,path,subsong,size,mtime,duration,artist,album,title,clips,dim,vectors "
                             "FROM tracks WHERE status=1 AND model_id=?1 AND frontend_version=?2 ORDER BY id",
                             -1, &s, nullptr),
          db_, "prepare");
    sqlite3_bind_text(s, 1, model_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(s, 2, frontend_version);
    std::vector<TrackRecord> out;
    while (sqlite3_step(s) == SQLITE_ROW) {
        TrackRecord r;
        r.id = sqlite3_column_int64(s, 0);
        r.path = col_text(s, 1);
        r.subsong = sqlite3_column_int(s, 2);
        r.size = sqlite3_column_int64(s, 3);
        r.mtime = sqlite3_column_int64(s, 4);
        r.duration = sqlite3_column_double(s, 5);
        r.artist = col_text(s, 6);
        r.album = col_text(s, 7);
        r.title = col_text(s, 8);
        r.model_id = model_id;
        r.frontend_version = frontend_version;
        r.clips = sqlite3_column_int(s, 9);
        r.dim = sqlite3_column_int(s, 10);
        if (with_vectors) {
            const void* b = sqlite3_column_blob(s, 11);
            int nb = sqlite3_column_bytes(s, 11);
            if (b && nb == r.clips * r.dim * 2) {
                r.vectors.resize(size_t(r.clips) * r.dim);
                memcpy(r.vectors.data(), b, size_t(nb));
            } else {
                continue;  // corrupt row: skip
            }
        }
        out.push_back(std::move(r));
    }
    sqlite3_finalize(s);
    return out;
}

int64_t Store::count(TrackRecord::Status st) {
    sqlite3_stmt* s = nullptr;
    check(sqlite3_prepare_v2(db_, "SELECT count(*) FROM tracks WHERE status=?1", -1, &s, nullptr), db_, "prepare");
    sqlite3_bind_int(s, 1, int(st));
    int64_t n = sqlite3_step(s) == SQLITE_ROW ? sqlite3_column_int64(s, 0) : 0;
    sqlite3_finalize(s);
    return n;
}

}  // namespace clap
