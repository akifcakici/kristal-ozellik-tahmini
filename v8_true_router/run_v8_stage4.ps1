param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$V8Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V8Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing Python not found: $PythonPath" }
if (-not (Test-Path -LiteralPath (Join-Path $V8Root 'artifacts\expert_predictions\complete.json'))) { throw 'Complete stage 3 first.' }
$env:PYTHONUNBUFFERED = '1'
Push-Location $ProjectRoot
try {
    Write-Host 'V8 STAGE 4: validation/guard-only hard expert selector fitting and policy freeze.'
    Write-Host 'No Qwen, embedding, TRAIN expert refit, downloads or test access. Ollama is not needed.'
    Write-Host 'Compare hard selection versus best fixed expert and fixed equal mixture; do not force a win.'
    & $PythonPath -m v8_true_router.fit_router
    if ($LASTEXITCODE -ne 0) { throw "Stage 4 stopped: $LASTEXITCODE" }
} finally { Pop-Location }
