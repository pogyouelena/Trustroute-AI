[CmdletBinding()]
param(
    [string]$ControllerUrl = "http://127.0.0.1:8000",
    [double]$Timeout = 5.0
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "ERROR: Project virtual environment not found at $python" -ForegroundColor Red
    exit 2
}

& $python -m scripts.lan_deployment health --url $ControllerUrl --timeout $Timeout
exit $LASTEXITCODE
