param(
    [string]$Output,
    [int]$Bootstrap = 2000,
    [switch]$ReportOnly
)
$ErrorActionPreference = 'Stop'
$FairRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$FairPython = Join-Path $FairRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $FairPython)) { throw 'Project .venv Python is missing.' }
if (-not $Output) { $Output = Join-Path $FairRoot 'results\real_research\fair_router_v6' }
Set-Location -LiteralPath $FairRoot
$env:PYTHONUNBUFFERED = '1'
Write-Host 'V6: identical query/physics/embedding information in matched control and retrieval variants.'
Write-Host 'Real independent routing decisions for volume, band-gap and direct/indirect; zero weights allowed.'
Write-Host 'Old caches and frozen results stay unchanged. No Qwen or embedding requests.'
Write-Host 'Selected-row structural audit reuses prior comparisons; only selected 900+2600 queries, no full-source search.'
Write-Host 'Equivalent/unresolved structures are excluded using inputs only; actual retained counts are reported.'
Write-Host 'Only missing development guard band-gap/classifier baselines may need real LLM-Prop CPU inference.'
Write-Host 'Existing MP and JARVIS outcomes are retrospective for this new architecture, not untouched confirmation.'
$FairPhases = @('prepare', 'fit', 'predict', 'score', 'report')
if ($ReportOnly) { $FairPhases = @('report') }
foreach ($FairPhase in $FairPhases) {
    Write-Host ('[phase] ' + $FairPhase)
    & $FairPython (Join-Path $FairRoot 'fair_router_v6.py') --phase $FairPhase --output $Output --bootstrap $Bootstrap
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host ('Results: ' + (Join-Path $Output 'evaluation.json'))
Write-Host ('Corrected report: ' + (Join-Path $FairRoot 'ACADEMIC_CORRECTIONS_V6.md'))
