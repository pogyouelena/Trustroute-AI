[CmdletBinding()]
param(
    [ValidateSet("cpu", "gpu", "cloud-llm")]
    [string]$Profile = "cpu",
    [string]$WorkerEnvFile = "",
    [string]$Python = "",
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

$validatorPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $validatorPython)) {
    Write-Host "ERROR: Project virtual environment not found at $validatorPython" -ForegroundColor Red
    exit 2
}

if (-not $WorkerEnvFile) {
    $WorkerEnvFile = Join-Path $root ".env.worker.$Profile"
}
if (-not (Test-Path $WorkerEnvFile)) {
    Write-Host "ERROR: Worker environment file not found: $WorkerEnvFile" -ForegroundColor Red
    exit 2
}

if (-not $Python) {
    $Python = $validatorPython
}
if (-not (Test-Path $Python)) {
    Write-Host "ERROR: Worker Python interpreter not found: $Python" -ForegroundColor Red
    exit 2
}

Write-Host "TrustRoute AI - Worker startup profile=$Profile"
& $validatorPython -m scripts.lan_deployment validate-worker --env-file $WorkerEnvFile
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Worker configuration validation failed; Worker was not started" -ForegroundColor Red
    exit 2
}

Write-Host "Worker will contact the Controller using profile $Profile and env file $WorkerEnvFile."
if ($CheckOnly) {
    Write-Host "Check-only mode: Worker configuration is valid."
    exit 0
}

& $Python -m scripts.run_worker --profile $Profile --env-file $WorkerEnvFile
exit $LASTEXITCODE
