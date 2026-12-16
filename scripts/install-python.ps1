# Installs Python 3.12 into tools\python when no usable python.exe is available.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$dest = Join-Path $root "tools\python"
$python = Join-Path $dest "python.exe"

if (Test-Path $python) { exit 0 }
if (Get-Command python -ErrorAction SilentlyContinue) { exit 0 }

$version = "3.12.8"
$url = "https://www.python.org/ftp/python/$version/python-$version-amd64.exe"
$installer = Join-Path $env:TEMP "guard-python-$version.exe"

Write-Host ">> Downloading Python $version..."
New-Item -ItemType Directory -Force -Path $dest | Out-Null
& curl.exe -L --fail --retry 3 -o $installer $url
if ($LASTEXITCODE -ne 0) { throw "Python download failed." }

Write-Host ">> Installing Python into tools\python..."
$args = @(
    "/quiet",
    "InstallAllUsers=0",
    "TargetDir=$dest",
    "Include_pip=1",
    "Include_test=0",
    "Include_doc=0",
    "PrependPath=0",
    "Shortcuts=0",
    "Include_launcher=0"
)
$proc = Start-Process -FilePath $installer -ArgumentList $args -Wait -PassThru
if ($proc.ExitCode -ne 0) { throw "Python installer exited with code $($proc.ExitCode)." }
Remove-Item $installer -Force -ErrorAction SilentlyContinue
if (-not (Test-Path $python)) { throw "python.exe was not installed." }
Write-Host ">> Python installed at $python"
