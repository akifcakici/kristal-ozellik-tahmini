$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
& $Python -m textedge_router.research_analysis `
  --root $Root `
  --output (Join-Path $Root "results\textedge_ood_research_summary.json") `
  --atlas (Join-Path $Root "results\textedge_ood_error_atlas.csv") `
  --minimum-group 30
if ($LASTEXITCODE -ne 0) { throw "TextEdge OOD arastirma analizi basarisiz." }
Write-Host "Ablation ve hata atlasi tamamlandi."
