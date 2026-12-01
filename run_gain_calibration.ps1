param([ValidateSet('diagnose','develop')][string]$Phase='diagnose')
$ErrorActionPreference='Stop'
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) { throw 'Project Python environment is missing.' }
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
Push-Location $PSScriptRoot
try {
    $logDirectory=Join-Path $PSScriptRoot 'results\project_maintenance'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    $logPath=Join-Path $logDirectory ('gain_'+$Phase+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'.log')
    try {
        $ErrorActionPreference='Continue'
        & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'gain_calibration_research.py') $Phase 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath
        $phaseExitCode=$LASTEXITCODE
    } finally { $ErrorActionPreference='Stop' }
    if ($phaseExitCode -ne 0) { throw "Phase stopped ($phaseExitCode). Checkpoints preserved. Log: $logPath" }
} finally { Pop-Location }
