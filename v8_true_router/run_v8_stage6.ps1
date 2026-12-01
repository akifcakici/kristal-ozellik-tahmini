param([string]$PythonPath, [int]$Bootstrap = 2000)
$ErrorActionPreference = 'Stop'
$V8Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V8Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing Python not found: $PythonPath" }
if (-not (Test-Path -LiteralPath (Join-Path $V8Root 'artifacts\evaluation_predictions\all_predictions_frozen.json'))) { throw 'Complete stage 5 first.' }
$env:PYTHONUNBUFFERED = '1'
Push-Location $ProjectRoot
try {
    Write-Host 'V8 STAGE 6: scoring ONLY from frozen predictions; no Qwen, embeddings, training or retrieval.'
    Write-Host 'Open true targets after lock verification; preserve all fixed rows and policy decisions.'
    Write-Host 'Compute real metrics, paired cluster CI95/tests and Holm correction; cache each statistical contrast.'
    Write-Host 'Ollama is not required. Statistics can take minutes, not another inference run.'
    & $PythonPath -m v8_true_router.score_evaluation --bootstrap $Bootstrap
    if ($LASTEXITCODE -ne 0) { throw "Stage 6 stopped: $LASTEXITCODE" }
} finally { Pop-Location }
