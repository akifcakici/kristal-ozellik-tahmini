$ErrorActionPreference = 'Stop'
$ExternalRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExternalPython = Join-Path $ExternalRoot '.venv\Scripts\python.exe'
$ExternalHelper = Join-Path $ExternalRoot '.venv_robocrys_lockbox\Scripts\python.exe'
Set-Location -LiteralPath $ExternalRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
if (-not (Test-Path -LiteralPath $ExternalHelper)) {
    & $ExternalPython -m venv (Join-Path $ExternalRoot '.venv_robocrys_lockbox')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$ExternalMarker = Join-Path $ExternalRoot '.venv_robocrys_lockbox\ready.json'
if (-not (Test-Path -LiteralPath $ExternalMarker)) {
    Write-Host 'Install actual Robocrystallographer in an isolated environment; existing model environment stays unchanged.'
    & $ExternalHelper -m pip install 'robocrys==0.2.13' ijson requests tqdm
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Set-Content -LiteralPath $ExternalMarker -Value '{"installed":true}' -Encoding UTF8
}
foreach ($ExternalPhase in @('prepare','predict','labels','score','report')) {
    Write-Host ('[external JARVIS] ' + $ExternalPhase)
    & $ExternalPython jarvis_external_lockbox.py $ExternalPhase --helper $ExternalHelper
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host (Join-Path $ExternalRoot 'results\real_research\jarvis_external_lockbox\evaluation_full_statistics.json')
