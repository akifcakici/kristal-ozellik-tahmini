param([string]$Output, [int]$Bootstrap = 2000, [switch]$ReportOnly)
$ErrorActionPreference = 'Stop'
$ResumeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ResumePython = Join-Path $ResumeRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $ResumePython)) { throw 'Project Python environment is missing.' }
if (-not $Output) { $Output = Join-Path $ResumeRoot 'results\real_research\fair_router_v6' }
Set-Location -LiteralPath $ResumeRoot
$env:PYTHONUNBUFFERED = '1'
Write-Host 'Resume V6: preserve frozen sources, completed structure audit, dense vectors and guard inference.'
Write-Host 'Exclude only blank development labels with one shared complete-case cohort; no target imputation.'
Write-Host 'Evaluation cohorts and strict scoring checks stay unchanged.'
$ResumePhases = @('prepare', 'fit', 'predict', 'score', 'report')
if ($ReportOnly) { $ResumePhases = @('report') }
foreach ($ResumePhase in $ResumePhases) {
    Write-Host ('[phase] ' + $ResumePhase)
    & $ResumePython (Join-Path $ResumeRoot 'fair_router_v6_label_resume.py') --phase $ResumePhase --output $Output --bootstrap $Bootstrap
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host ('Complete: ' + (Join-Path $Output 'evaluation.json'))
