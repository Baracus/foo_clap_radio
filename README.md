# CLAP Radio for foobar2000

A foobar2000 component (64-bit) that makes playlists based on how your music *sounds*, not on its tags. There are two ways to make a playlist:

- **From a song.** Right-click one or more tracks and choose *Start CLAP Radio* for an endless radio that adapts when you skip, or *Playlist like these* for a playlist of tracks that sound like your selection.
- **From text.** Describe what you want to hear, for example "melancholic piano with soft strings", and get a playlist of the tracks in your library that match best.

![Playlist from description](docs/images/description.png)

Everything runs on your own PC. The analysis uses your GPU (any DirectX 12 card) and runs in the background while you listen.

## How it works

CLAP Radio uses **CLAP** (Contrastive Language-Audio Pretraining), a model from LAION that places audio and text in the same space. For every track it analyses a few short clips and stores one 512-number "fingerprint" (an embedding). Tracks that sound alike get fingerprints that are close together. A text description is turned into a fingerprint the same way, so it can be compared directly with your tracks.

- Model: `larger_clap_music_and_speech` (Apache-2.0), using the ONNX export by Xenova.
- Runs on ONNX Runtime with DirectML, so any DirectX 12 GPU works. If no GPU is available, it falls back to the CPU.
- Nothing is sent anywhere. The model is only downloaded once.

### Model download

The model is not included in the component. The first time you analyse, it is downloaded from Hugging Face (`huggingface.co/Xenova/larger_clap_music_and_speech`, about 750 MB). The download is pinned to a fixed commit, and each file is checked against a SHA-256 hash. An interrupted download resumes where it stopped. Files go to `<foobar profile>\foo_clap_radio\models\`.

## Install

1. In foobar2000, go to File > Preferences > Components > Install… and pick `foo_clap_radio-<version>.fb2k-component`.
2. Restart foobar2000.
3. Run **Library > CLAP Radio > Analyse library**. This downloads the model the first time, then analyses every Media Library track in the background. You can pause or cancel it, and it resumes after a restart. New and changed tracks are picked up automatically.

Upgrading from "Sonic radio" (0.5.0 or earlier): remove Sonic radio under Preferences > Components first and restart, then install CLAP Radio. Your analysed tracks and settings are kept.

## The database

The analysis results are stored in a small SQLite database, `clap_radio.db`. For each track it holds:
- the file path and subsong
- the file size and modification time, used to notice changed files
- the artist, album and title, used for the artist and album gaps
- the fingerprints of the analysed clips, stored as 16-bit floats

Failed files are listed with their error, so they are not retried until the file changes. A library of 35,000 tracks takes roughly 150 MB.

Everything CLAP Radio stores lives in the foobar2000 profile folder, next to foobar's own configuration. That covers the database, the model, `foo_clap_radio.log` and `failed.log`:

| Install | Folder |
|---|---|
| Standard | `%APPDATA%\foobar2000-v2\foo_clap_radio` |
| Portable | `<foobar folder>\profile\foo_clap_radio` |

You can find it with **Preferences > Tools > CLAP Radio**, which shows the folder and the number of analysed tracks. Because the database lives in the profile, it moves along with a portable install and is included when you back up your foobar2000 profile. Your settings are stored in foobar2000's own configuration. Music files are only read, never written to.

To start over, close foobar2000 and delete `clap_radio.db`. To remove everything, delete the whole folder.

## Making playlists

### From songs
Right-click one or more tracks > **CLAP Radio**:
- **Start CLAP Radio**: an endless radio in the "CLAP Radio" playlist. It keeps a few tracks queued ahead, and it slowly drifts with the music. If you skip a track within 30 seconds, it steers away from that sound. You can stop it from Library > CLAP Radio > Stop radio.
- **Playlist like these**: a new playlist of tracks that sound like your selection. If the selected tracks sound different from each other, their matches are mixed together instead of grouped.

### From text
Go to **Library > CLAP Radio > Playlist from description…**, type what you want to hear (for example "dark ambient drone" or "upbeat garage rock") and choose the number of tracks. This creates a new playlist named "CLAP: <your text>".

## Settings

Find these under Preferences > Tools > CLAP Radio:

![Settings page](docs/images/settings.png)

| Setting | Default | What it does |
|---|---|---|
| Adventurousness | middle | Familiar sticks to the closest matches; adventurous picks more freely |
| Playlist length | 50 | Tracks per new playlist |
| Artist gap | 10 | Tracks before the same artist may appear again |
| Album gap | 20 | Tracks before the same album may appear again |
| Candidate pool | 200 | How many of the best matches it picks from |
| Radio look-ahead | 5 | Tracks queued after the playing one |
| Radio follows the music | 30 % | How much the radio drifts towards each played track |
| Pull back to the seed | 20 % | How strongly the radio returns to the starting song |
| Skip penalty | 30 % | How hard a skip steers away |
| Skip threshold | 30 s | Leaving a track earlier than this counts as a skip |
| Query filter | empty | Only pick tracks matching a foobar2000 query, for example `NOT GENRE HAS christmas` |

## Building

You need Visual Studio 2026 (C++), CMake and 7-Zip. For the unit tests you also need Python 3 with `tools\fixtures\requirements.txt`.

1. Run `tools\fetch_deps.ps1` to download the dependencies: the foobar2000 SDK, ONNX Runtime, DirectML, SQLite and the others.
2. Build from a "x64 Native Tools" command prompt:

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The build output is `build\foo_clap_radio.fb2k-component`.

To run the unit tests, first run `tools\fetch_deps.ps1 -Models`, which exports the ONNX models to `models\`. Then run `build\clap-radio-tests.exe`. The tests compare the C++ code against reference outputs from the original PyTorch model. The reference files are in `tests\fixtures`, and `tools\fixtures\make_fixtures.py` regenerates them from synthetic audio (`make_synth_sources.py`), so the repo contains no real music.

## Credits

- LAION CLAP model (Apache-2.0), ONNX export by Xenova
- ONNX Runtime (MIT)
- DirectML (Microsoft)
- SQLite (public domain)
- r8brain-free-src (MIT)
- nlohmann/json (MIT)
- foobar2000 SDK
