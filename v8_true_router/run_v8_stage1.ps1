param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$V8Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V8Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing Python not found: $PythonPath" }
$env:PYTHONUNBUFFERED = '1'
Push-Location $ProjectRoot
try {
    Write-Host 'V8 STAGE 1 ONLY: snapshot V7, register independent experts and development protocol.'
    Write-Host 'No models, Qwen, embeddings, downloads, scoring or structural matching.'
    Write-Host 'The V7 snapshot duplicates its result directory; ensure sufficient disk space.'
    & $PythonPath -m v8_true_router.prepare
    if ($LASTEXITCODE -ne 0) { throw "Stage 1 stopped: $LASTEXITCODE" }
} finally { Pop-Location }
