param(
    [switch]$RescoreOnly,
    [switch]$FullStatistics,
    [string]$PublicationOutput,
    [string]$V4Output
)
$ErrorActionPreference = 'Stop'
$PhysicsRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PhysicsPython = Join-Path $PhysicsRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $PhysicsPython)) { throw 'Project Python environment is missing.' }
if (-not $PublicationOutput) { $PublicationOutput = Join-Path $PhysicsRoot 'results\real_research\publication_benchmark_mp_fresh' }
if (-not $V4Output) { $V4Output = Join-Path $PhysicsRoot 'results\real_research\physics_v4' }
Set-Location -LiteralPath $PhysicsRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$PhysicsArgs = @('--publication', $PublicationOutput, '--output', $V4Output)
if ($RescoreOnly) { $PhysicsArgs += '--rescore-only' }
if ($FullStatistics) { $PhysicsArgs += '--full-statistics' }
if ($RescoreOnly) {
    Write-Host 'Fast point rescore of existing v4 predictions; no feature preparation/fitting.'
} else {
    Write-Host 'v4: existing Qwen/dense/download caches are read-only; no language-model/embedding requests.'
    Write-Host 'First run prepares cell-atom metadata and missing guard neighbor IDs, then fits development experts.'
    Write-Host 'Initial preparation may take minutes. Completed stages are checkpointed for resume.'
}
if ($FullStatistics) { Write-Host 'Optional volume bootstrap/tests enabled; this takes longer than point rescoring.' }
& $PhysicsPython physics_volume_router.py @PhysicsArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($FullStatistics) { $PhysicsResultName = 'evaluation_full_statistics.json' } else { $PhysicsResultName = 'evaluation.json' }
Write-Host ('v4 results: ' + (Join-Path $V4Output $PhysicsResultName))
