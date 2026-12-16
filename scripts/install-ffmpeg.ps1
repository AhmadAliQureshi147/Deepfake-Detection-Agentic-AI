# Downloads a portable Windows ffmpeg into tools\ffmpeg\bin when none is on PATH.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$destBin = Join-Path $root "tools\ffmpeg\bin"
$ffmpeg = Join-Path $destBin "ffmpeg.exe"

if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    exit 0
}
if (Test-Path $ffmpeg) {
    exit 0
}

$url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
$zip = Join-Path $env:TEMP "guard-ffmpeg.zip"
$unpack = Join-Path $env:TEMP "guard-ffmpeg-unpack"

Write-Host ">> Downloading portable ffmpeg..."
New-Item -ItemType Directory -Force -Path $destBin | Out-Null
if (Test-Path $unpack) { Remove-Item $unpack -Recurse -Force }
New-Item -ItemType Directory -Force -Path $unpack | Out-Null

& curl.exe -L --fail --retry 3 -o $zip $url
if ($LASTEXITCODE -ne 0) { throw "ffmpeg download failed." }

tar -xf $zip -C $unpack
if ($LASTEXITCODE -ne 0) { throw "ffmpeg archive could not be unpacked." }

$exe = Get-ChildItem $unpack -Recurse -Filter ffmpeg.exe | Select-Object -First 1
if (-not $exe) { throw "ffmpeg.exe was not in the downloaded archive." }
Copy-Item (Join-Path $exe.DirectoryName "*") $destBin -Force
Remove-Item $zip -Force -ErrorAction SilentlyContinue
Remove-Item $unpack -Recurse -Force -ErrorAction SilentlyContinue

if (-not (Test-Path $ffmpeg)) { throw "ffmpeg.exe was not installed." }
Write-Host ">> ffmpeg installed at $ffmpeg"
