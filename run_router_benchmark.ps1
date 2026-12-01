$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
Set-Location -LiteralPath $projectRoot
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
$env:GRAPHRAG_API_KEY = "ollama"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Proje sanal ortami bulunamadi. Once setup.ps1 calistirin."
}

& $python .\router_ui.py
if ($LASTEXITCODE -ne 0) { throw "Benchmark arayuzu hata koduyla kapandi." }
