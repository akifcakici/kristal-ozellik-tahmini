$ErrorActionPreference = 'Stop'
$ReaderRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ReaderPython = Join-Path $ReaderRoot '.venv\Scripts\python.exe'
$ReaderHelper = Join-Path $ReaderRoot '.venv_robocrys_lockbox\Scripts\python.exe'
Set-Location -LiteralPath $ReaderRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
if (-not (Test-Path -LiteralPath $ReaderHelper)) { throw 'Existing installed helper environment was not found.' }
Write-Host 'Resume preserved source download/packages; numeric JSON reader repair only.'
Write-Host 'Original frozen scripts, models, selection rules and archive remain unchanged.'
foreach ($ReaderPhase in @('prepare','predict','labels','score','report')) {
    Write-Host ('[JARVIS reader resume] ' + $ReaderPhase)
    & $ReaderPython jarvis_reader_resume.py $ReaderPhase --helper $ReaderHelper
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host (Join-Path $ReaderRoot 'results\real_research\jarvis_external_lockbox\evaluation_full_statistics.json')
