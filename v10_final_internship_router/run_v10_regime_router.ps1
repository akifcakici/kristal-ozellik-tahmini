param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (-not $PythonPath) { $PythonPath = Join-Path $Root '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Research Python not found: $PythonPath" }
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
Write-Host 'V10 | read-only V9 caches | no Ollama, embedding generation, LLM-Prop inference or PDF.'
Write-Host 'Reuse V10 cache; first run extracts calibration confidence from existing vectors.'
Push-Location $Root
try {
    & $PythonPath -m v10_final_internship_router.regime_router.run
    if ($LASTEXITCODE -ne 0) { throw "V10 stopped ($LASTEXITCODE). V9 and saved V10 artifacts are preserved." }
} finally { Pop-Location }
