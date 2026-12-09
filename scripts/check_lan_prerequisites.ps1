[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$WorkerEnvFile = ""
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "ERROR: Project virtual environment not found at $python" -ForegroundColor Red
    exit 2
}

Write-Host "TrustRoute AI - LAN prerequisite check"
Write-Host "Project root: $root"

Write-Host "`n--- Local IPv4 candidates ---"
$addresses = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.IPAddress -ne "127.0.0.1" -and
        -not $_.IPAddress.StartsWith("169.254.")
    } |
    Select-Object InterfaceAlias, InterfaceIndex, IPAddress, PrefixLength
if ($addresses) {
    $addresses | Format-Table -AutoSize
} else {
    Write-Host "WARN: no non-loopback, non-APIPA IPv4 address found"
}

Write-Host "`n--- Controller port ---"
$listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
if ($listener) {
    Write-Host "ERROR: Port $Port is already in use" -ForegroundColor Red
    exit 2
}
Write-Host "Port $Port is available"

Write-Host "`n--- Firewall profiles (read-only) ---"
Get-NetFirewallProfile |
    Select-Object Name, Enabled, DefaultInboundAction, DefaultOutboundAction |
    Format-Table -AutoSize

Write-Host "`n--- Secure tunnel tools (read-only) ---"
$sshClient = Get-Command ssh -ErrorAction SilentlyContinue
$sshd = Get-Service -Name sshd -ErrorAction SilentlyContinue
if ($sshClient) { Write-Host "OpenSSH client: $($sshClient.Source)" }
else { Write-Host "WARN: OpenSSH client not found" }
if ($sshd) { Write-Host "OpenSSH server: $($sshd.Status)" }
else { Write-Host "WARN: OpenSSH server (sshd) is not installed/registered" }

Write-Host "`n--- Controller configuration ---"
& $python -m scripts.lan_deployment validate-controller
$controllerExit = $LASTEXITCODE
if ($controllerExit -ne 0) {
    Write-Host "ERROR: Controller configuration is invalid" -ForegroundColor Red
    exit 2
}

if ($WorkerEnvFile) {
    Write-Host "`n--- Worker configuration ---"
    & $python -m scripts.lan_deployment validate-worker --env-file $WorkerEnvFile
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Worker configuration is invalid" -ForegroundColor Red
        exit 2
    }
}

Write-Host "`nLAN prerequisite check complete. No firewall or TLS configuration was changed."
exit 0
