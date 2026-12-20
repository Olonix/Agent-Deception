param([ValidateRange(1, 65535)] [int]$Port = 8094)

$ErrorActionPreference = 'Stop'
$server = Join-Path $PSScriptRoot 'runtime/llama-server.exe'
$listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if (-not $listeners) {
    Write-Host "Qwen4 is not running on port $Port."
    return
}

$processes = foreach ($ownerId in ($listeners.OwningProcess | Select-Object -Unique)) {
    Get-Process -Id $ownerId
}
foreach ($process in $processes) {
    if ($process.Path -ne $server) {
        throw "Port $Port is occupied by another application (PID $($process.Id))."
    }
}
foreach ($process in $processes) {
    Stop-Process -InputObject $process
    if (-not $process.WaitForExit(10000)) { throw 'Qwen4 did not stop.' }
}
Write-Host "Qwen4 stopped on port $Port."
