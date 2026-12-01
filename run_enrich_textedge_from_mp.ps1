$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if ([string]::IsNullOrWhiteSpace($env:MP_API_KEY)) {
  throw "Once MP_API_KEY ortam degiskenini tanimlayin. Anahtar dosyaya kaydedilmez."
}
$Data = Join-Path $Root "data\textedge_protocols\leakage_clean"
& $Python -m textedge_router.mp_enrichment `
  --train (Join-Path $Data "train.csv") `
  --validation (Join-Path $Data "validation.csv") `
  --test (Join-Path $Data "test.csv") `
  --cache (Join-Path $Root "data\materials_project_current\property_cache.jsonl") `
  --output-root (Join-Path $Root "data\textedge_protocols\mp_current_enriched")
if ($LASTEXITCODE -ne 0) { throw "Materials Project veri zenginlestirme durdu." }
