param(
    [ValidateSet('all','check','register','prepare','dev-predict','dev-freeze','final-predict','final-score')]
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
$phases = if ($Phase -eq 'all') {
    @('prepare','dev-predict','dev-freeze','final-predict','final-score')
} else { @($Phase) }
Push-Location $PSScriptRoot
try {
    Write-Host "AFLOW REST: separate archive study; old AFLUX results and checkpoints are preserved."
    Write-Host "300 blind inputs: 60 validation, 60 guard, 180 final; structural stress reported descriptively."
    foreach ($step in $phases) {
        Write-Host "AFLOW REST safe router | $step"
        $delays = @(30,60,120)
        for ($attempt = 0; $attempt -le $delays.Count; $attempt++) {
            & $PythonPath -X utf8 -B (Join-Path $PSScriptRoot 'aflow_rest_safe_router.py') $step
            $code = $LASTEXITCODE
            if ($code -eq 0) { break }
            if ($code -ne 75 -or $attempt -ge $delays.Count) {
                throw "Archive study stopped at $step ($code). Checkpoints preserved."
            }
            $seconds = $delays[$attempt]
            Write-Host "AFLOW connection interrupted. Retrying $step from its last checkpoint in $seconds seconds."
            Start-Sleep -Seconds $seconds
        }
    }
} finally { Pop-Location }
