$ErrorActionPreference = 'Stop'
$QuotaRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$QuotaPython = Join-Path $QuotaRoot '.venv\Scripts\python.exe'
$QuotaHelper = Join-Path $QuotaRoot '.venv_robocrys_lockbox\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $QuotaPython)) { throw 'Existing model Python environment is missing.' }
if (-not (Test-Path -LiteralPath $QuotaHelper)) { throw 'Existing Robocrystallographer environment is missing; preserve installed packages.' }
Set-Location -LiteralPath $QuotaRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
Write-Host 'Requested lockbox: 200 Standard + 200 Composition-OOD + 200 Structural Stress.'
Write-Host 'Stop an older JARVIS run with Ctrl+C before starting this quota run.'
Write-Host 'Existing source/audit/description caches are reused; old four-model weights and thresholds remain frozen.'
Write-Host 'Accepted quota progress is separate from examined candidate count; each cohort stops immediately at quota.'
foreach ($QuotaPhase in @('prepare','predict','labels','score','report')) {
    Write-Host ('[JARVIS 600 quota] ' + $QuotaPhase)
    & $QuotaPython jarvis_quota_lockbox.py $QuotaPhase --helper $QuotaHelper
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host (Join-Path $QuotaRoot 'results\real_research\jarvis_lockbox_600\evaluation_full_statistics.json')
