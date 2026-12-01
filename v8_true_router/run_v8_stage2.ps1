param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$V8Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V8Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing Python not found: $PythonPath" }
if (-not (Test-Path -LiteralPath (Join-Path $V8Root 'artifacts\v7_archive.json'))) { throw 'Complete stage 1 first.' }
$env:PYTHONUNBUFFERED = '1'
Push-Location $ProjectRoot
try {
    Write-Host 'V8 STAGE 2: verify existing train/development identities and real dense/HyDE/atom caches.'
    Write-Host 'No Qwen, embedding, model fit, structural matching, downloads or test scoring.'
    Write-Host 'Existing incomplete HyDE coverage is reported honestly, never substituted.'
    & $PythonPath -m v8_true_router.bind_caches
    if ($LASTEXITCODE -ne 0) { throw "Stage 2 stopped: $LASTEXITCODE" }
} finally { Pop-Location }
