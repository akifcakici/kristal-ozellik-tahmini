param([string]$Output)
$ErrorActionPreference = 'Stop'
$ScoreResumeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScoreResumePython = Join-Path $ScoreResumeRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $ScoreResumePython)) { throw 'Project Python environment is missing.' }
if (-not $Output) { $Output = Join-Path $ScoreResumeRoot 'results\real_research\publication_benchmark_mp_fresh' }
Set-Location -LiteralPath $ScoreResumeRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
Write-Host 'Resume ONLY scoring from frozen predictions; reuse completed statistical checkpoints.'
& $ScoreResumePython publication_score_resume.py --output $Output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ('Complete: ' + (Join-Path $Output 'evaluation.json'))
