param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$V8Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V8Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing Python not found: $PythonPath" }
if (-not (Test-Path -LiteralPath (Join-Path $V8Root 'artifacts\router_development\policy_frozen.json'))) { throw 'Complete stage 4 first.' }
$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Push-Location $ProjectRoot
try {
    Write-Host 'V8 STAGE 5: frozen predictions on 2599 previously audited MP/JARVIS inputs.'
    Write-Host 'Retrospective evaluation, not untouched confirmation. No refitting or query target access.'
    Write-Host 'Keep qwen3:4b running. Reuse existing genuine HyDE/dense/LLM-Prop caches.'
    Write-Host 'Only missing HyDE requests are new; each response/vector/crystal is checkpointed. This can take hours.'
    & $PythonPath -m v8_true_router.predict_evaluation
    if ($LASTEXITCODE -ne 0) { throw "Stage 5 stopped: $LASTEXITCODE" }
} finally { Pop-Location }
