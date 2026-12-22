# Downloads portable Node.js into tools\node when node is not already on PATH.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$dest = Join-Path $root "tools\node"
$node = Join-Path $dest "node.exe"

if (Get-Command node -ErrorAction SilentlyContinue) { exit 0 }
if (Test-Path $node) { exit 0 }

$version = "v22.17.0"
$url = "https://nodejs.org/dist/$version/node-$version-win-x64.zip"
$zip = Join-Path $env:TEMP "guard-node.zip"
$unpack = Join-Path $env:TEMP "guard-node-unpack"

Write-Host ">> Downloading portable Node.js $version..."
if (Test-Path $unpack) { Remove-Item $unpack -Recurse -Force }
New-Item -ItemType Directory -Force -Path $unpack | Out-Null
& curl.exe -L --fail --retry 3 -o $zip $url
if ($LASTEXITCODE -ne 0) { throw "Node.js download failed." }
tar -xf $zip -C $unpack
if ($LASTEXITCODE -ne 0) { throw "Node.js archive could not be unpacked." }

$exe = Get-ChildItem $unpack -Recurse -Filter node.exe | Select-Object -First 1
if (-not $exe) { throw "node.exe was not in the downloaded archive." }
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item (Join-Path $exe.DirectoryName "*") $dest -Recurse -Force
Remove-Item $zip -Force -ErrorAction SilentlyContinue
Remove-Item $unpack -Recurse -Force -ErrorAction SilentlyContinue
if (-not (Test-Path $node)) { throw "node.exe was not installed." }
Write-Host ">> Node.js installed at $node"
