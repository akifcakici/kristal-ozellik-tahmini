$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Data = Join-Path $Root "data\textedge_protocols\ood_holdouts\composition_ood"
$Results = Join-Path $Root "results"
$OOD = Join-Path $Results "ood_router\composition_ood"
$Checkpoint = Get-ChildItem (Join-Path $Root "external\LLM-Prop\official_artifacts\extracted\checkpoints\*band_gap*.pt") | Select-Object -First 1
if (-not (Test-Path -LiteralPath $Python)) { throw "Python ortami bulunamadi." }
if ($null -eq $Checkpoint) { throw "Band-gap checkpoint bulunamadi." }

Write-Host "Composition-OOD HyDE test: 1469 kosullu sorgu, kaldigi yerden devam eder."
& $Python -m textedge_router.hyde_predictor generate `
  --evaluation (Join-Path $Data "test.csv") `
  --dense (Join-Path $OOD "vector_knn_test_full_k4.csv") `
  --lexical (Join-Path $OOD "lexical_knn_test_full.csv") `
  --trigger-policy (Join-Path $Results "hyde_trigger_policy.json") `
  --output (Join-Path $OOD "hyde_test_conditional.jsonl") `
  --model qwen3:4b --max-tokens 128
if ($LASTEXITCODE -ne 0) { throw "HyDE metin uretimi durdu; ayni komutla devam edilebilir." }

& $Python -m textedge_router.hyde_predictor predict `
  --index-uri (Join-Path $Root "data\textedge_protocols\leakage_clean\dense_index") `
  --evaluation (Join-Path $Data "test.csv") `
  --cache (Join-Path $OOD "hyde_test_conditional.jsonl") `
  --output (Join-Path $OOD "hyde_test_conditional.csv") `
  --llmprop-root (Join-Path $Root "external\LLM-Prop") `
  --checkpoint $Checkpoint.FullName --neighbors 8
if ($LASTEXITCODE -ne 0) { throw "HyDE retrieval tahmini basarisiz." }

& $Python -m textedge_router.prediction_router_v2 evaluate `
  --results-dir $OOD `
  --policy (Join-Path $OOD "router_policy.json") `
  --model (Join-Path $OOD "router_model.joblib") `
  --old-policy (Join-Path $Results "textedge_prediction_router_policy_frozen.json") `
  --output (Join-Path $OOD "router_test.csv")
if ($LASTEXITCODE -ne 0) { throw "Tam OOD router testi basarisiz." }

Write-Host "Composition-OOD bes uzmanli test tamamlandi."
