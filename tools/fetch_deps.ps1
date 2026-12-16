# Fetch third-party dependencies and models into third_party/ and models/ (both partly git-ignored).
# Run from the repo root: powershell -ExecutionPolicy Bypass -File tools\fetch_deps.ps1 [-Models]
param([switch]$Models)
$ErrorActionPreference = 'Stop'
$tp = Join-Path $PSScriptRoot '..\third_party'
New-Item -ItemType Directory -Force $tp | Out-Null

function Get-Nupkg($id, $ver, $dest) {
    if (Test-Path (Join-Path $tp $dest)) { return }
    $z = Join-Path $env:TEMP "$dest.zip"
    Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/$id/$ver/$id.$ver.nupkg" -OutFile $z -UseBasicParsing
    Expand-Archive $z (Join-Path $tp $dest) -Force
}
function Get-GitHubZip($repo, $branch, $dest) {
    if (Test-Path (Join-Path $tp $dest)) { return }
    $z = Join-Path $env:TEMP "$dest.zip"; $x = Join-Path $env:TEMP "${dest}_x"
    Invoke-WebRequest "https://codeload.github.com/$repo/zip/refs/heads/$branch" -OutFile $z -UseBasicParsing
    Expand-Archive $z $x -Force
    Move-Item (Get-ChildItem $x)[0].FullName (Join-Path $tp $dest)
}

# ONNX Runtime: the DirectML build (also has the CPU provider). Its NuGet package stops at 1.24.4.
Get-Nupkg 'microsoft.ml.onnxruntime.directml' '1.24.4' 'onnxruntime-dml'
Get-Nupkg 'microsoft.ai.directml' '1.15.4' 'directml'
Get-GitHubZip 'mackron/dr_libs' 'master' 'dr_libs'
Get-GitHubZip 'avaneev/r8brain-free-src' 'master' 'r8brain'
$j = Join-Path $tp 'nlohmann\include\nlohmann'
if (-not (Test-Path "$j\json.hpp")) {
    New-Item -ItemType Directory -Force $j | Out-Null
    Invoke-WebRequest 'https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp' -OutFile "$j\json.hpp" -UseBasicParsing
}

# SQLite amalgamation (statically linked) and Catch2 (tests)
if (-not (Test-Path (Join-Path $tp 'sqlite\sqlite3.c'))) {
    $z = Join-Path $env:TEMP 'sqlite.zip'; $x = Join-Path $env:TEMP 'sqlite_x'
    Invoke-WebRequest 'https://sqlite.org/2026/sqlite-amalgamation-3550000.zip' -OutFile $z -UseBasicParsing
    Expand-Archive $z $x -Force
    Move-Item (Get-ChildItem $x)[0].FullName (Join-Path $tp 'sqlite')
}
# foobar2000 SDK (pinned). Needs 7-Zip. The CMake source list is third_party/foobar2000_sdk_sources.cmake (committed).
$fb = Join-Path $tp 'foobar2000_sdk'
if (-not (Test-Path $fb)) {
    $z = Join-Path $env:TEMP 'SDK-2026-12-03.7z'
    Invoke-WebRequest 'https://www.foobar2000.org/downloads/SDK-2026-12-03.7z' -OutFile $z -UseBasicParsing
    $7z = (Get-Command 7z -ErrorAction SilentlyContinue).Source
    if (-not $7z) { $7z = Join-Path $env:ProgramFiles '7-Zip\7z.exe' }
    if (-not (Test-Path $7z)) { throw '7-Zip is needed to unpack the foobar2000 SDK (https://www.7-zip.org)' }
    & $7z x $z "-o$fb" -y | Out-Null
}
$c2 = Join-Path $tp 'catch2'
if (-not (Test-Path "$c2\catch_amalgamated.cpp")) {
    New-Item -ItemType Directory -Force $c2 | Out-Null
    foreach ($f in 'catch_amalgamated.hpp', 'catch_amalgamated.cpp') {
        Invoke-WebRequest "https://raw.githubusercontent.com/catchorg/Catch2/v3.16.1/extras/$f" -OutFile "$c2\$f" -UseBasicParsing
    }
}

if ($Models) {
    # Dev-time Python (tools/fixtures/requirements.txt) exports the CLAP models to ONNX.
    $py = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
    $root = Join-Path $PSScriptRoot '..'
    foreach ($m in 'larger_clap_music_and_speech', 'larger_clap_music') {
        & $py -c "from huggingface_hub import snapshot_download as s; s('laion/$m', local_dir=r'$root\models\src\$m', allow_patterns=['*.json','*.txt','pytorch_model.bin'])"
        & $py (Join-Path $PSScriptRoot 'fixtures\export_clap.py') "$root\models\src\$m" "$root\models\$m"
    }
}
