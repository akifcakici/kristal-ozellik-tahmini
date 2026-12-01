$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runtime = Join-Path $Root ".venv-mp"
$Python = Join-Path $Runtime "Scripts\python.exe"
Set-Location -LiteralPath $Root

$Inventory = Join-Path $Root "data\materials_project_current\summary_inventory.jsonl"
if (-not (Test-Path -LiteralPath $Inventory)) {
  $ApiKey = [string]$env:MP_API_KEY
  if ([string]::IsNullOrWhiteSpace($ApiKey) -or $ApiKey.Trim().Length -ne 32 -or $ApiKey -match "BURAYA|ANAHTAR|YOUR") {
    throw "Gecerli 32 karakterlik Materials Project API anahtari gerekli. Ornek metni degil, materialsproject.org/api sayfasindaki gercek anahtari kullanin."
  }
}
if (-not (Test-Path -LiteralPath $Python)) {
  py -3.12 -m venv $Runtime
  & $Python -m pip install --upgrade pip
  & $Python -m pip install mp-api
}

$Data = Join-Path $Root "data\textedge_protocols\leakage_clean"
& $Python -m textedge_router.mp_external_lockbox `
  --historical (Join-Path $Data "train.csv") `
  --historical (Join-Path $Data "validation.csv") `
  --historical (Join-Path $Data "test.csv") `
  --inventory $Inventory `
  --output-root (Join-Path $Root "data\textedge_protocols\mp_current_external_strict_lockbox_500") `
  --sample-size 500 `
  --selection-tier strict
if ($LASTEXITCODE -ne 0) { throw "Materials Project dis test olusturma durdu." }
