#include "model_fetch.h"

#include <windows.h>
#include <bcrypt.h>
#include <winhttp.h>

#include <format>
#include <fstream>
#include <stdexcept>

#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "bcrypt.lib")

namespace clapradio {

namespace fs = std::filesystem;

namespace {
constexpr const wchar_t* kHost = L"huggingface.co";
constexpr const char* kRepo = "Xenova/larger_clap_music_and_speech";
constexpr const char* kCommit = "e9fd5ac1dbf3280936a7fc3ec8a020453ff184db";

struct Handle {
    HINTERNET h = nullptr;
    explicit Handle(HINTERNET x) : h(x) {}
    ~Handle() {
        if (h) WinHttpCloseHandle(h);
    }
    operator HINTERNET() const { return h; }
};

std::runtime_error win_error(const char* what) {
    return std::runtime_error(std::format("{} failed (Windows error {})", what, GetLastError()));
}

std::string sha256_file(const fs::path& p, const std::atomic<bool>& cancel) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0)
        throw std::runtime_error("SHA-256 not available");
    if (BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        throw std::runtime_error("SHA-256 not available");
    }
    std::ifstream f(p, std::ios::binary);
    std::vector<char> buf(1 << 20);
    while (f && !cancel) {
        f.read(buf.data(), std::streamsize(buf.size()));
        if (f.gcount() > 0) BCryptHashData(hash, reinterpret_cast<PUCHAR>(buf.data()), ULONG(f.gcount()), 0);
    }
    unsigned char out[32];
    BCryptFinishHash(hash, out, 32, 0);
    BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(alg, 0);
    std::string hex;
    for (unsigned char c : out) hex += std::format("{:02x}", c);
    return hex;
}

// Appends the remote file to `part` starting at its current size. Returns when complete.
void fetch(HINTERNET session, const ModelFile& mf, const fs::path& part, const std::atomic<bool>& cancel,
           const std::function<void(uint64_t)>& on_bytes) {
    for (int attempt = 0;; ++attempt) {
        std::error_code ec;
        uint64_t have = fs::exists(part, ec) ? fs::file_size(part, ec) : 0;
        if (have > mf.size) {
            fs::remove(part, ec);
            have = 0;
        }
        if (have == mf.size) return;
        try {
            Handle conn(WinHttpConnect(session, kHost, INTERNET_DEFAULT_HTTPS_PORT, 0));
            if (!conn) throw win_error("WinHttpConnect");
            const std::string path = std::format("/{}/resolve/{}/{}", kRepo, kCommit, mf.remote);
            const std::wstring wpath(path.begin(), path.end());
            Handle req(WinHttpOpenRequest(conn, L"GET", wpath.c_str(), nullptr, WINHTTP_NO_REFERER,
                                          WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE));
            if (!req) throw win_error("WinHttpOpenRequest");
            std::wstring headers;
            if (have) headers = std::format(L"Range: bytes={}-\r\n", have);
            if (!WinHttpSendRequest(req, headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
                                    headers.empty() ? 0 : DWORD(-1), WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
                !WinHttpReceiveResponse(req, nullptr))
                throw win_error("download request");
            DWORD status = 0, sz = sizeof(status);
            WinHttpQueryHeaders(req, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                                &status, &sz, WINHTTP_NO_HEADER_INDEX);
            if (status == 200 && have) {  // server ignored the range: start over
                fs::remove(part, ec);
                have = 0;
            } else if (status != 200 && status != 206) {
                throw std::runtime_error(std::format("server answered HTTP {} for {}", status, mf.remote));
            }
            std::ofstream out(part, std::ios::binary | std::ios::app);
            if (!out) throw std::runtime_error("cannot write " + part.string());
            std::vector<char> buf(256 * 1024);
            for (;;) {
                if (cancel) throw std::runtime_error("cancelled");
                DWORD got = 0;
                if (!WinHttpReadData(req, buf.data(), DWORD(buf.size()), &got)) throw win_error("WinHttpReadData");
                if (got == 0) break;
                out.write(buf.data(), got);
                if (!out) throw std::runtime_error("disk write failed for " + part.string());
                on_bytes(got);
            }
            out.close();
            if (fs::file_size(part, ec) != mf.size)
                throw std::runtime_error(std::format("connection closed early on {}", mf.remote));
            return;
        } catch (const std::exception&) {
            if (cancel || attempt >= 4) throw;
            Sleep(2000u << attempt);  // retry, resuming from what is on disk
        }
    }
}
}  // namespace

const std::vector<ModelFile>& model_files() {
    static const std::vector<ModelFile> files = {
        {L"preprocessor_config.json", "preprocessor_config.json", 541,
         "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753"},
        {L"tokenizer_config.json", "tokenizer_config.json", 1392,
         "2c964a338683aec3695ea37687271e75b40905233f5d2a5bbb9be8cb40c4d0a0"},
        {L"vocab.json", "vocab.json", 798293, "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e"},
        {L"merges.txt", "merges.txt", 456318, "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"},
        {L"audio_encoder.onnx", "onnx/audio_model.onnx", 281749092,
         "3ecc72d27740e2a09ced20cf22fd6244122e5e506008763a0f368b3b4ff6eac8"},
        {L"text_encoder.onnx", "onnx/text_model.onnx", 501513769,
         "96c0f248bfaabe5d467958245beb0243e387ed628251e3b407b856848379e89c"},
    };
    return files;
}

uint64_t model_total_bytes() {
    uint64_t t = 0;
    for (const auto& f : model_files()) t += f.size;
    return t;
}

void download_model(const fs::path& dir, const std::atomic<bool>& cancel,
                    const std::function<void(uint64_t, uint64_t)>& progress) {
    fs::create_directories(dir);
    const uint64_t total = model_total_bytes();
    uint64_t done = 0;
    for (const auto& f : model_files())
        if (fs::exists(dir / f.name)) done += f.size;
    progress(done, total);
    if (done == total) return;

    Handle session(WinHttpOpen(L"foo_clap_radio", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                               WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session) throw win_error("WinHttpOpen");
    DWORD redirect = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
    WinHttpSetOption(session, WINHTTP_OPTION_REDIRECT_POLICY, &redirect, sizeof(redirect));
    WinHttpSetTimeouts(session, 30000, 30000, 30000, 60000);

    for (const auto& f : model_files()) {
        const fs::path final_path = dir / f.name;
        if (fs::exists(final_path)) continue;
        const fs::path part = fs::path(final_path) += L".part";
        std::error_code ec;
        const uint64_t base = done;
        const uint64_t already = fs::exists(part, ec) ? std::min<uint64_t>(fs::file_size(part, ec), f.size) : 0;
        uint64_t got = already;
        progress(base + got, total);
        fetch(session, f, part, cancel, [&](uint64_t n) {
            got += n;
            progress(base + std::min(got, f.size), total);
        });
        const std::string h = sha256_file(part, cancel);
        if (cancel) throw std::runtime_error("cancelled");
        if (h != f.sha256) {
            fs::remove(part, ec);
            throw std::runtime_error(std::format("checksum mismatch on {}, the partial file was deleted", f.remote));
        }
        fs::rename(part, final_path);
        done += f.size;
        progress(done, total);
    }
}

}  // namespace clapradio
