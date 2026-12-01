$ErrorActionPreference = 'Stop'
$CohortRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CohortPython = Join-Path $CohortRoot '.venv\Scripts\python.exe'
$CohortHelper = Join-Path $CohortRoot '.venv_robocrys_lockbox\Scripts\python.exe'
Set-Location -LiteralPath $CohortRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
Write-Host 'Protocol v2: 100 largest-atom structurally independent stress inputs; no labels/predictions used to define cohorts.'
Write-Host 'All four fitted models and router thresholds remain frozen; reuse downloads, structures and descriptions.'
foreach ($CohortPhase in @('prepare','predict','labels','score','report')) {
    Write-Host ('[JARVIS cohort v2] ' + $CohortPhase)
    & $CohortPython jarvis_cohort_v2_resume.py $CohortPhase --helper $CohortHelper
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host (Join-Path $CohortRoot 'results\real_research\jarvis_external_lockbox\evaluation_full_statistics.json')
