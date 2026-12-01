param([ValidateSet('check','develop','status')][string]$Phase='check')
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
    $logPath=Join-Path $logDirectory ('directness_alignment_'+$Phase+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff')+'.log')
    try {
        $ErrorActionPreference='Continue'
        & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'directness_task_alignment.py') $Phase 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath -Append
        $phaseExitCode=$LASTEXITCODE
    } finally { $ErrorActionPreference='Stop' }
    if ($phaseExitCode -ne 0) { throw "Phase stopped ($phaseExitCode). Checkpoints retained. Log: $logPath" }
} finally { Pop-Location }
