[CmdletBinding()]
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "ERROR: Project virtual environment not found at $python" -ForegroundColor Red
    exit 2
}

if ($BindHost -notin @("127.0.0.1", "localhost", "::1")) {
    Write-Host "ERROR: Stage 5.1 starts the Controller on loopback only. Publish it through an approved TLS reverse proxy or secure tunnel." -ForegroundColor Red
    exit 2
}

Write-Host "TrustRoute AI - Controller LAN startup (loopback behind secure tunnel/TLS)"
& $python -m scripts.lan_deployment validate-controller
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Controller configuration validation failed; Controller was not started" -ForegroundColor Red
    exit 2
}

$listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
if ($listener) {
    Write-Host "ERROR: Port $Port is already in use; Controller was not started" -ForegroundColor Red
    exit 2
}

Write-Host "Controller will listen on $BindHost`:$Port. Do not expose this port directly to the LAN."
if ($CheckOnly) {
    Write-Host "Check-only mode: configuration and port are valid."
    exit 0
}

& $python -m uvicorn backend.main:app --host $BindHost --port $Port
exit $LASTEXITCODE
