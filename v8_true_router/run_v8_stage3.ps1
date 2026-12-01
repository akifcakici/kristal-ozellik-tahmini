param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$V8Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V8Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing Python not found: $PythonPath" }
if (-not (Test-Path -LiteralPath (Join-Path $V8Root 'artifacts\cache_bindings\bindings.json'))) { throw 'Complete stage 2 first.' }
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Push-Location $ProjectRoot
try {
    Write-Host 'V8 STAGE 3: real independent expert predictions on development inputs only.'
    Write-Host 'Keep Ollama running with qwen3:4b. Missing HyDE requests are checkpointed one by one.'
    Write-Host 'Reuse all existing dense/HyDE/LLM-Prop caches. Fit separate Structured models on TRAIN only.'
    Write-Host 'No router fit, test scoring, downloads or new structural matching. This stage may take time.'
    & $PythonPath -m v8_true_router.build_experts
    if ($LASTEXITCODE -ne 0) { throw "Stage 3 stopped: $LASTEXITCODE" }
} finally { Pop-Location }
