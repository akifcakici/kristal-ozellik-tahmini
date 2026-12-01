$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv-mp\Scripts\python.exe"
$Lockbox = Join-Path $Root "data\textedge_protocols\mp_current_external_strict_lockbox_500"
$OutputDir = Join-Path $Root "results\mp_external_confirm50"
Set-Location -LiteralPath $Root

if (-not (Test-Path -LiteralPath $Python)) { throw ".venv-mp bulunamadi." }
if ([string]::IsNullOrWhiteSpace($env:MP_API_KEY) -or $env:MP_API_KEY.Trim().Length -ne 32) {
  throw "Gecerli 32 karakterlik MP_API_KEY gerekli."
}
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

& $Python -m textedge_router.mp_robocrys_enrichment `
  --features (Join-Path $Lockbox "external_features.csv") `
  --structure-cache (Join-Path $Lockbox "structure_cache.jsonl") `
  --description-cache (Join-Path $Lockbox "robocrys_description_cache.jsonl") `
  --output (Join-Path $OutputDir "external_features_robocrys.csv") `
  --manifest (Join-Path $OutputDir "robocrys_manifest.json") `
  --offset 250 `
  --limit 50 `
  --finalize-limit
if ($LASTEXITCODE -ne 0) { throw "50 kristallik Robocrys asamasi durdu." }

& $Python -m textedge_router.blind_external `
  --features (Join-Path $OutputDir "external_features_robocrys.csv") `
  --output (Join-Path $OutputDir "blind_input.csv")
if ($LASTEXITCODE -ne 0) { throw "50 kristallik kor girdi olusturulamadi." }

Write-Host "Tamamlandi: bagimsiz 50 kristallik etiketsiz girdi hazir."
