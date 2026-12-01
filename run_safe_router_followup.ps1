param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) { $PythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Research Python not found: $PythonPath" }
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Push-Location $PSScriptRoot
try {
    & $PythonPath -B -m safe_router_followup.run historical
    if ($LASTEXITCODE -ne 0) { throw "Safe router follow-up stopped ($LASTEXITCODE)." }
} finally { Pop-Location }
