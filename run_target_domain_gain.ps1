param([ValidateSet('check','develop')][string]$Phase='check')
$ErrorActionPreference='Stop'
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
Push-Location $PSScriptRoot
try {
    $logPath=Join-Path $PSScriptRoot ('results\project_maintenance\domain_gain_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'.log')
    try {
        $ErrorActionPreference='Continue'
        & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'target_domain_gain_research.py') $Phase 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath
        $phaseExitCode=$LASTEXITCODE
    } finally { $ErrorActionPreference='Stop' }
    if ($phaseExitCode -ne 0) { throw "Phase stopped ($phaseExitCode). Checkpoints preserved. Log: $logPath" }
} finally { Pop-Location }
