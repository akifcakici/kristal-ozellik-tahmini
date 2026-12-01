$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv-mp\Scripts\python.exe"
$Lockbox = Join-Path $Root "data\textedge_protocols\mp_current_external_strict_lockbox_500"
Set-Location -LiteralPath $Root

if (-not (Test-Path -LiteralPath $Python)) { throw ".venv-mp bulunamadi." }
if ([string]::IsNullOrWhiteSpace($env:MP_API_KEY) -or $env:MP_API_KEY.Trim().Length -ne 32) {
  throw "Gecerli 32 karakterlik MP_API_KEY gerekli."
}
& $Python -c "import robocrys" 2>$null
if ($LASTEXITCODE -ne 0) { & $Python -m pip install robocrys }

& $Python -m textedge_router.mp_robocrys_enrichment `
  --features (Join-Path $Lockbox "external_features.csv") `
  --structure-cache (Join-Path $Lockbox "structure_cache.jsonl") `
  --description-cache (Join-Path $Lockbox "robocrys_description_cache.jsonl") `
  --output (Join-Path $Lockbox "external_features_robocrys.csv") `
  --manifest (Join-Path $Lockbox "robocrys_manifest.json") `
  --limit 250 `
  --finalize-limit
if ($LASTEXITCODE -ne 0) { throw "Robocrys tam uretimi durdu." }

# Etiket dosyasina dokunmadan, sonraki uzman tahminleri icin kor inputu dondur.
$BlindOutput = Join-Path $Root "results\mp_external_500\blind_input_robocrys.csv"
& $Python -m textedge_router.blind_external `
  --features (Join-Path $Lockbox "external_features_robocrys.csv") `
  --output $BlindOutput
if ($LASTEXITCODE -ne 0) { throw "Kor dis tahmin girdisi olusturulamadi." }

Write-Host "Tamamlandi: 250 kristalin Robocrys aciklamalari ve etiketsiz tahmin girdisi hazir."
Write-Host "Etiketler acilmadi: $BlindOutput"
