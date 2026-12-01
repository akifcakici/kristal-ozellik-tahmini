$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
$env:GRAPHRAG_API_KEY = "ollama"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Proje ortami bulunamadi. Once .\setup.ps1 dosyasini calistirin."
}

$venvVersion = & $python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($LASTEXITCODE -ne 0 -or $venvVersion -notin @("3.11", "3.12", "3.13")) {
    throw "Proje ortami gecersiz. setup.ps1 ile Python 3.11-3.13 ortamini yeniden kurun."
}


try {
    $ollamaModels = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 5
}
catch {
    throw "Ollama calismiyor. Ollama'yi acip qwen3:4b ve embeddinggemma modellerini yukleyin."
}
$modelNames = @($ollamaModels.models | ForEach-Object { $_.name })
$requiredModels = @("qwen3:4b", "embeddinggemma")
$embeddingManifest = Join-Path $projectRoot "mof_graphrag_expanded\output\embedding_manifest.json"
if (Test-Path -LiteralPath $embeddingManifest) {
    $embeddingMetadata = Get-Content -LiteralPath $embeddingManifest -Raw | ConvertFrom-Json
    if ($embeddingMetadata.model -in @("mof_lsa128", "minilm_l6_chunked384")) { $requiredModels = @("qwen3:4b-instruct-2507-q4_K_M") }
}
foreach ($requiredModel in $requiredModels) {
    if (-not ($modelNames -contains $requiredModel -or $modelNames -contains "$requiredModel`:latest")) {
        throw "Ollama modeli eksik: $requiredModel. 'ollama pull $requiredModel' komutunu calistirin."
    }
}

Set-Location -LiteralPath $projectRoot
& $python .\graphrag_app.py @args
if ($LASTEXITCODE -ne 0) {
    throw "GraphRAG uygulamasi hata koduyla kapandi: $LASTEXITCODE"
}
