# One command (Windows PowerShell):  .\run.ps1
# Builds the pinned image and runs every scenario; falls back to a local venv when Docker is missing or not running.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path out | Out-Null
$useDocker = $false
if (Get-Command docker -ErrorAction SilentlyContinue) {
    # Installed but the daemon is not running -> local venv instead. (Windows PowerShell 5.1
    # turns docker's stderr into an exception under "Stop", hence the try.)
    try { docker info *> $null; $useDocker = ($LASTEXITCODE -eq 0) } catch { $useDocker = $false }
}
if ($useDocker) {
    docker build -t apms:latest .
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    docker run --rm -v "${PWD}\out:/app/out" apms:latest @args
} else {
    if (-not (Test-Path .venv)) {
        python -m venv .venv
        .\.venv\Scripts\python -m pip install --require-hashes --no-deps -r requirements.lock
    }
    $env:PYTHONPATH = "src"; $env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"
    .\.venv\Scripts\python -m apms run-all --clients data/clients.json --out out @args
}
$code = $LASTEXITCODE
Write-Host "Report: out\report.html"
exit $code
