param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $PythonPath) { $PythonPath = Join-Path $root '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Python not found: $PythonPath" }
$env:PYTHONUTF8 = '1'
Push-Location $root
try {
    & $PythonPath -X utf8 -B -m v10_final_internship_router.calibrated_channels
    if ($LASTEXITCODE -ne 0) { throw "Channel calibration stopped ($LASTEXITCODE)." }
} finally { Pop-Location }
