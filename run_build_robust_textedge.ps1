$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Python ortami bulunamadi: $Python" }

$Source = Join-Path $Root "data\textedge_protocols\leakage_clean"
$Output = Join-Path $Root "data\textedge_protocols\robust"
$OODOutput = Join-Path $Root "data\textedge_protocols\ood_holdouts"
$Results = Join-Path $Root "results"

& $Python -m textedge_router.robust_split `
  --train (Join-Path $Source "train.csv") `
  --validation (Join-Path $Source "validation.csv") `
  --test (Join-Path $Source "test.csv") `
  --output-root $Output
if ($LASTEXITCODE -ne 0) { throw "Guclu benchmark splitleri olusturulamadi." }

foreach ($Strategy in @("composition_disjoint", "prototype_disjoint")) {
  $StrategyRoot = Join-Path $Output $Strategy
  & $Python -m textedge_router.audit `
    --train (Join-Path $StrategyRoot "train.csv") `
    --validation (Join-Path $StrategyRoot "validation.csv") `
    --test (Join-Path $StrategyRoot "test.csv") `
    --output (Join-Path $Results "textedge_${Strategy}_audit.json")
  if ($LASTEXITCODE -ne 0) { throw "$Strategy denetimi basarisiz." }
}

& $Python -m textedge_router.ood_holdout `
  --train (Join-Path $Source "train.csv") `
  --validation (Join-Path $Source "validation.csv") `
  --test (Join-Path $Source "test.csv") `
  --output-root $OODOutput
if ($LASTEXITCODE -ne 0) { throw "OOD holdout splitleri olusturulamadi." }

foreach ($Strategy in @("composition_ood", "prototype_ood")) {
  $StrategyRoot = Join-Path $OODOutput $Strategy
  & $Python -m textedge_router.audit `
    --train (Join-Path $StrategyRoot "train.csv") `
    --validation (Join-Path $StrategyRoot "validation.csv") `
    --test (Join-Path $StrategyRoot "test.csv") `
    --output (Join-Path $Results "textedge_${Strategy}_audit.json")
  if ($LASTEXITCODE -ne 0) { throw "$Strategy denetimi basarisiz." }
}

Write-Host "TextEdge robust benchmarkleri, OOD holdout'lari ve sizinti denetimleri tamamlandi."
