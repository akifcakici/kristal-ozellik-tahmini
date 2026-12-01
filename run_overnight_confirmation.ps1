param(
    [ValidateRange(1,72)][int]$MaxHours=24,
    [ValidateRange(5,180)][int]$StallMinutes=30
)
$ErrorActionPreference='Stop'
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) { throw 'Project Python environment is missing.' }
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
Push-Location $PSScriptRoot
try {
    Write-Host 'Overnight supervision: temporary sleep prevention; transport retries; checkpoint resume.'
    & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'overnight_confirmation_guard.py') --hours $MaxHours --stall-minutes $StallMinutes
    $guardExitCode=$LASTEXITCODE
    if ($guardExitCode -eq 0) {
        Get-Content -LiteralPath (Join-Path $PSScriptRoot 'results\real_research\directness_confirmation\report.md') -Encoding UTF8
    } else { throw "Guard stopped ($guardExitCode). Check results\project_maintenance\overnight_confirmation_status.json." }
} finally { Pop-Location }
