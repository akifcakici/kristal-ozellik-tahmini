$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Predictions = Join-Path $Root "results\five_expert_router_test.csv"
if (-not (Test-Path -LiteralPath $Python)) { throw "Python ortami bulunamadi." }
if (-not (Test-Path -LiteralPath $Predictions)) { throw "Dondurulmus router tahminleri bulunamadi." }

foreach ($Strategy in @("composition_ood", "prototype_ood")) {
  & $Python -m textedge_router.ood_evaluate `
    --holdout-test (Join-Path $Root "data\textedge_protocols\ood_holdouts\$Strategy\test.csv") `
    --predictions $Predictions `
    --strategy $Strategy `
    --output (Join-Path $Root "results\five_expert_router_${Strategy}_test.json")
  if ($LASTEXITCODE -ne 0) { throw "$Strategy OOD degerlendirmesi basarisiz." }
}
