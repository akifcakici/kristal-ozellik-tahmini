$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$SourceResults = Join-Path $Root "results"
$OldPolicy = Join-Path $SourceResults "textedge_prediction_router_policy_frozen.json"
if (-not (Test-Path -LiteralPath $Python)) { throw "Python ortami bulunamadi." }

foreach ($Strategy in @("composition_ood", "prototype_ood")) {
  Write-Host "[$Strategy] prediction dosyalari filtreleniyor"
  $Data = Join-Path $Root "data\textedge_protocols\ood_holdouts\$Strategy"
  $Output = Join-Path $SourceResults "ood_router\$Strategy"
  New-Item -ItemType Directory -Force -Path $Output | Out-Null
  & $Python -m textedge_router.subset_predictions `
    --source-results $SourceResults `
    --validation (Join-Path $Data "validation.csv") `
    --test (Join-Path $Data "test.csv") `
    --output-dir $Output
  if ($LASTEXITCODE -ne 0) { throw "$Strategy prediction filtreleme basarisiz." }

  Write-Host "[$Strategy] router yalniz OOD validation ile donduruluyor"
  & $Python -m textedge_router.prediction_router_v2 freeze `
    --results-dir $Output `
    --old-policy $OldPolicy `
    --output-policy (Join-Path $Output "router_policy.json") `
    --output-model (Join-Path $Output "router_model.joblib") `
    --selection-data "${Strategy}_validation_only"
  if ($LASTEXITCODE -ne 0) { throw "$Strategy router freeze basarisiz." }

  Write-Host "[$Strategy] dondurulmus router OOD testte olculuyor"
  & $Python -m textedge_router.prediction_router_v2 evaluate `
    --results-dir $Output `
    --policy (Join-Path $Output "router_policy.json") `
    --model (Join-Path $Output "router_model.joblib") `
    --old-policy $OldPolicy `
    --output (Join-Path $Output "router_test.csv")
  if ($LASTEXITCODE -ne 0) { throw "$Strategy router test basarisiz." }
}

Write-Host "OOD-validation router deneyleri tamamlandi."
