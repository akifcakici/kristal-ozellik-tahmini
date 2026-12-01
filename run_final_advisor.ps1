param(
    [switch]$ReportOnly,
    [string]$PublicationOutput,
    [string]$V4Output,
    [string]$Output
)
$ErrorActionPreference = 'Stop'
$AdvisorRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$AdvisorPython = Join-Path $AdvisorRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $AdvisorPython)) { throw 'Project Python environment is missing.' }
if (-not $PublicationOutput) { $PublicationOutput = Join-Path $AdvisorRoot 'results\real_research\publication_benchmark_mp_fresh' }
if (-not $V4Output) { $V4Output = Join-Path $AdvisorRoot 'results\real_research\physics_v4' }
if (-not $Output) { $Output = Join-Path $AdvisorRoot 'results\real_research\final_advisor' }
Set-Location -LiteralPath $AdvisorRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$AdvisorArgs = @('--publication', $PublicationOutput, '--v4', $V4Output, '--output', $Output)
if ($ReportOnly) { $AdvisorArgs += '--report-only' }
Write-Host 'Existing v4 policies, predictions, Qwen, dense and MP caches remain unchanged.'
Write-Host 'Add validation/guard-only no-RAG physics control; checkpoint paired statistics.'
Write-Host 'Audit strict lockbox eligibility. A previously screened candidate is not untouched.'
Write-Host 'No new Ollama, embedding, acquisition or v4-training calls.'
& $AdvisorPython final_advisor_pipeline.py @AdvisorArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ('Advisor report: ' + (Join-Path $AdvisorRoot 'FRIDAY_ADVISOR_REPORT.md'))
Write-Host ('Results and LaTeX tables: ' + $Output)
