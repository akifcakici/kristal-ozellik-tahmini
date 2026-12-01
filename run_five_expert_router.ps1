$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Proje Python ortami bulunamadi: $python"
}
Set-Location -LiteralPath $root
if (Test-Path -LiteralPath (Join-Path $root "data\SYNTHETIC_MANIFEST.json")) {
    Write-Host "Sentetik yeniden kurulum: bes uzmanli yerel ornek calistiriliyor. Bilimsel deney sonucu degildir."
    & $python -m textedge_router.demo
    if ($LASTEXITCODE -ne 0) { throw "Yerel ornek basarisiz." }
    exit 0
}

function Invoke-Python {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Python adimi hata koduyla durdu: $LASTEXITCODE" }
}

$data = ".\data\textedge_protocols\leakage_clean"
$results = ".\results"
$checkpoint = Get-ChildItem ".\external\LLM-Prop\official_artifacts\extracted\checkpoints\*band_gap*.pt" | Select-Object -First 1
if ($null -eq $checkpoint) { throw "Band-gap checkpoint bulunamadi." }

function Run-IfMissing([string]$Path, [scriptblock]$Action) {
    if (Test-Path -LiteralPath $Path) {
        Write-Host "[hazir] $Path"
    } else {
        & $Action
        if (-not (Test-Path -LiteralPath $Path)) { throw "Beklenen cikti olusmadi: $Path" }
    }
}

Write-Host "1/7 Structured uzman"
Run-IfMissing "$results\structured_validation_full.csv" {
    Invoke-Python -m textedge_router.structured_predictor --train "$data\train.csv" --evaluation "$data\validation.csv" --output "$results\structured_validation_full.csv" --model-output "$results\structured_prediction_model.joblib" --evaluation-split validation
}
Run-IfMissing "$results\structured_test_full.csv" {
    Invoke-Python -m textedge_router.structured_predictor --train "$data\train.csv" --evaluation "$data\test.csv" --output "$results\structured_test_full.csv" --model-input "$results\structured_prediction_model.joblib" --evaluation-split test
}

Write-Host "2/7 Relation-Graph RAG uzman"
Run-IfMissing "$results\graph_knn_validation_full.csv" {
    Invoke-Python -m textedge_router.graph_predictor --database "$data\textedge.sqlite" --evaluation "$data\validation.csv" --output "$results\graph_knn_validation_full.csv" --build-graph --neighbors 8 --candidate-limit 128
}
Run-IfMissing "$results\graph_knn_test_full.csv" {
    Invoke-Python -m textedge_router.graph_predictor --database "$data\textedge.sqlite" --evaluation "$data\test.csv" --output "$results\graph_knn_test_full.csv" --neighbors 8 --candidate-limit 128
}

Write-Host "3/7 HyDE tetikleme politikasi (yalniz validation, etiketsiz)"
Run-IfMissing "$results\hyde_trigger_policy.json" {
    Invoke-Python -m textedge_router.hyde_predictor fit-trigger --dense "$results\vector_knn_validation_full_k4.csv" --lexical "$results\lexical_knn_validation_full.csv" --output "$results\hyde_trigger_policy.json" --quantile 0.90
}

Write-Host "4/7 HyDE validation (kesilirse kaldigi yerden devam eder)"
Invoke-Python -m textedge_router.hyde_predictor generate --evaluation "$data\validation.csv" --dense "$results\vector_knn_validation_full_k4.csv" --lexical "$results\lexical_knn_validation_full.csv" --trigger-policy "$results\hyde_trigger_policy.json" --output "$results\hyde_validation_conditional.jsonl" --model qwen3:4b --max-tokens 128
Run-IfMissing "$results\hyde_validation_conditional.csv" {
    Invoke-Python -m textedge_router.hyde_predictor predict --index-uri "$data\dense_index" --evaluation "$data\validation.csv" --cache "$results\hyde_validation_conditional.jsonl" --output "$results\hyde_validation_conditional.csv" --llmprop-root ".\external\LLM-Prop" --checkpoint $checkpoint.FullName --neighbors 8
}

Write-Host "5/7 Router validation'da donduruluyor"
Invoke-Python -m textedge_router.prediction_router_v2 freeze --results-dir $results --old-policy "$results\textedge_prediction_router_policy_frozen.json" --output-policy "$results\five_expert_router_policy.json" --output-model "$results\five_expert_router_model.joblib"

Write-Host "6/7 HyDE kapali test gereksinimi kontrol ediliyor"
$frozen = Get-Content -Raw -LiteralPath "$results\five_expert_router_policy.json" | ConvertFrom-Json
$hydeUseful = $false
foreach ($route in $frozen.routes.PSObject.Properties.Value) {
    $hasHydeModel = $route.available_error_models -contains "hyde"
    $hydeChangesPrediction = [double]$route.expert_llmprop_baseline_weights.hyde -lt 0.999999
    if ($route.activated -and $hasHydeModel -and $hydeChangesPrediction) { $hydeUseful = $true }
}
if ($hydeUseful) {
    Write-Host "Validation HyDE'yi etkinlestirdi; ayni etiketsiz politika kapali testte calisiyor."
    Invoke-Python -m textedge_router.hyde_predictor generate --evaluation "$data\test.csv" --dense "$results\vector_knn_test_full_k4.csv" --lexical "$results\lexical_knn_test_full.csv" --trigger-policy "$results\hyde_trigger_policy.json" --output "$results\hyde_test_conditional.jsonl" --model qwen3:4b --max-tokens 128
    Run-IfMissing "$results\hyde_test_conditional.csv" {
        Invoke-Python -m textedge_router.hyde_predictor predict --index-uri "$data\dense_index" --evaluation "$data\test.csv" --cache "$results\hyde_test_conditional.jsonl" --output "$results\hyde_test_conditional.csv" --llmprop-root ".\external\LLM-Prop" --checkpoint $checkpoint.FullName --neighbors 8
    }
} else {
    Write-Host "Validation HyDE'yi etkinlestirmedi; test etiketi acilmadan pahali HyDE test cagrisi atlandi."
}

Write-Host "7/7 Dondurulmus router kapali testte olculuyor"
Invoke-Python -m textedge_router.prediction_router_v2 evaluate --results-dir $results --policy "$results\five_expert_router_policy.json" --model "$results\five_expert_router_model.joblib" --old-policy "$results\textedge_prediction_router_policy_frozen.json" --output "$results\five_expert_router_test.csv"
Write-Host "Tamamlandi: $results\five_expert_router_test.csv.manifest.json"
