param(
    [ValidateSet('all','register','prepare','dev-predict','dev-freeze','final-predict','final-score')]
    [string]$Phase = 'all',
    [string]$PythonPath
)
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) { $PythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Research Python not found: $PythonPath" }
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$phases = if ($Phase -eq 'all') { @('prepare','dev-predict','dev-freeze','final-predict','final-score') } else { @($Phase) }
Push-Location $PSScriptRoot
try {
    foreach ($step in $phases) {
        Write-Host "AFLOW safe router | $step"
        & $PythonPath -B -m safe_router_followup.aflow_study_run $step
        if ($LASTEXITCODE -ne 0) { throw "Study stopped at $step ($LASTEXITCODE). Completed checkpoints preserved." }
    }
} finally { Pop-Location }
