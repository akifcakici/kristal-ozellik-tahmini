param([switch]$Install, [switch]$Download, [switch]$TestOnly)
$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"
$ResearchRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ResearchPython = Join-Path $ResearchRoot ".venv\Scripts\python.exe"
Set-Location -LiteralPath $ResearchRoot
if (-not (Test-Path -LiteralPath $ResearchPython)) { throw "Proje Python ortami bulunamadi." }
function Invoke-ResearchPython {
    & $ResearchPython @args
    if ($LASTEXITCODE -ne 0) { throw "Arastirma asamasi basarisiz: $args" }
}
if ($Install) {
    Invoke-ResearchPython -m pip install -r requirements.txt
    Invoke-ResearchPython -m pip install torch==2.6.0 transformers==4.56.2 sentence-transformers==5.1.1 optimum==2.1.0 optimum-onnx==0.1.0 onnxruntime onnx sentencepiece safetensors gdown scikit-learn joblib scipy
}
if ($Download) {
    Invoke-ResearchPython research_sources.py
    Invoke-ResearchPython restore_public_data.py
    foreach ($Asset in @("textedge", "checkpoints", "ollama")) { Invoke-ResearchPython download_research_models.py $Asset }
}
if (-not $TestOnly) {
    Write-Host "[1/9] Veri ve mevcut dosyalar kontrol ediliyor; hazir dosyalar yeniden uretilmez."
    if (-not (Test-Path -LiteralPath "mof_graphrag_expanded\output\manifest.json")) {
        Invoke-ResearchPython expanded_pipeline.py
    }
    foreach ($Benchmark in @("150", "600", "1100")) {
        $BenchmarkVersion = if ($Benchmark -eq "150") { "v4" } else { "v1" }
        if (-not (Test-Path -LiteralPath ("data\mof_benchmark_" + $Benchmark + "_" + $BenchmarkVersion + ".json"))) {
            Invoke-ResearchPython ("benchmark_mof_" + $Benchmark + ".py") generate
        }
    }
    if (-not (Test-Path -LiteralPath "data\textedge_real\leakage_clean\train.csv")) { Invoke-ResearchPython build_research_inputs.py }
    if (-not (Test-Path -LiteralPath "mof_graphrag_expanded\settings.yaml")) {
        Invoke-ResearchPython -m graphrag init --root mof_graphrag_expanded --model qwen3:4b --embedding embeddinggemma
    }
    $SemanticReady = $false
    Write-Host "[2/9] Gercek semantik MOF indeksi yukleniyor veya checkpointten tamamlaniyor."
    if (Test-Path -LiteralPath "mof_graphrag_expanded\output\embedding_manifest.json") {
        $Metadata = Get-Content "mof_graphrag_expanded\output\embedding_manifest.json" -Raw | ConvertFrom-Json
        $SemanticReady = $Metadata.model -eq "minilm_l6_chunked384"
    }
    if (-not $SemanticReady) {
        Invoke-ResearchPython real_mof_vectors.py build
    }
    Invoke-ResearchPython real_mof_vectors.py verify
    Write-Host "[3/9] Yerel Ollama ve zorunlu qwen3:4b baglantisi hazirlaniyor."
    try {
        $null = Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
    } catch {
        $env:OLLAMA_MODELS = Join-Path $ResearchRoot "external\ollama\models"
        $env:OLLAMA_HOST = "127.0.0.1:11434"
        $env:OLLAMA_NUM_PARALLEL = "1"
        $env:OLLAMA_MAX_LOADED_MODELS = "1"
        Start-Process -FilePath (Join-Path $ResearchRoot "external\ollama\ollama.exe") -ArgumentList "serve" -WindowStyle Hidden
        $Available = $false
        for ($Attempt=0; $Attempt -lt 20; $Attempt++) {
            Start-Sleep -Seconds 1
            try { $null = Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 2; $Available=$true; break } catch {}
        }
        if (-not $Available) { throw "Yerel Ollama baslatilamadi." }
    }
    $QwenModels = Invoke-RestMethod "http://localhost:11434/api/tags" -TimeoutSec 10
    if (-not ($QwenModels.models.name -contains "qwen3:4b")) { Invoke-ResearchPython pull_ollama_model.py qwen3:4b }
    try {
        $null = Invoke-RestMethod "http://127.0.0.1:11436/v1/embeddings" -Method Post -ContentType "application/json" -Body '{"model":"minilm_l6_chunked384","input":["healthcheck"]}' -TimeoutSec 15
    } catch {
        Start-Process -FilePath $ResearchPython -ArgumentList @("real_mof_vectors.py", "serve") -WorkingDirectory $ResearchRoot -WindowStyle Hidden
    }
    try {
        $ReaderHealth = Invoke-RestMethod "http://127.0.0.1:11438/v1/models" -TimeoutSec 3
        if ($ReaderHealth.protocol -ne "qwen-reader-v2") { throw "Incompatible reader endpoint" }
    } catch {
        Start-Process -FilePath $ResearchPython -ArgumentList @("qwen_cache_server.py", "--port", "11438") -WorkingDirectory $ResearchRoot -WindowStyle Hidden
    }
    $ReaderReady = $false
    for ($Attempt=0; $Attempt -lt 20; $Attempt++) {
        try {
            $ReaderHealth = Invoke-RestMethod "http://127.0.0.1:11438/v1/models" -TimeoutSec 2
            if ($ReaderHealth.protocol -eq "qwen-reader-v2") { $ReaderReady=$true; break }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $ReaderReady) { throw "Cached reader endpoint 11438 could not start." }
    Invoke-ResearchPython configure_semantic_runtime.py
    if (-not (Test-Path -LiteralPath "results\real_research\textedge_public\evaluation.json")) {
        throw "Onceki gercek LLM-Prop referans deneyi bulunamadi; sentetik veya TF-IDF gecisi yapilmayacak."
    }
    Write-Host "[4/9] Kristal vektorleri, LLM-Prop tahminleri ve Qwen karar onbellegi yukleniyor."
    Write-Host "      Validation taramasi ve tahmin ilerlemesi asagida gosterilecek."
    Invoke-ResearchPython semantic_volume_experiment.py --stacked --stage tune
    Write-Host "[5/9] v3 testleri ve etiketsiz girdilerden secilmis yeni yuksek hacimli OOD testi."
    Write-Host "      Eski kumeler cache'den okunur; yalniz yeni OOD kristalleri icin yeni tahminler gerekir."
    Invoke-ResearchPython semantic_volume_experiment.py --stacked --stage evaluate
    Write-Host "[6/9] Gercek Qwen ile GraphRAG baglantisi dogrulaniyor."
    Invoke-ResearchPython verify_real_runtime.py --output results/real_research/semantic_v3/graphrag_live_query.json
}
Write-Host "[7/9] Testler calisiyor. Testler uzun surebilir; pytest ilerlemesi asagidadir."
Invoke-ResearchPython -m pytest -q -ra --junitxml=results/real_research/all-tests.xml
if (-not $TestOnly) {
    Write-Host "[8/9] Olculen metrikler ve hedef karsilastirmasi evaluation.json dosyasina yaziliyor."
    Invoke-ResearchPython finalize_semantic_research.py
}
Write-Host "[9/9] Tamamlandi."
Write-Host ("Sonuc dosyasi: " + (Join-Path $ResearchRoot "results\real_research\semantic_v3\evaluation.json"))
