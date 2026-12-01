param(
    [ValidateSet('check','predict','score','status','all')][string]$Phase='status',
    [ValidateRange(0,10)][int]$TransportRetries=5
)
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
    $logPath=Join-Path $logDirectory ('three_property_'+$Phase+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff')+'.log')
    $retriesUsed=0
    while ($true) {
        try {
            $ErrorActionPreference='Continue'
            & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'complete_crystal_validation.py') $Phase 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath -Append
            $phaseExitCode=$LASTEXITCODE
        } finally { $ErrorActionPreference='Stop' }
        if ($phaseExitCode -eq 0) { break }
        if ($phaseExitCode -ne 75 -or $Phase -notin @('score','all') -or $retriesUsed -ge $TransportRetries) {
            throw "Phase stopped ($phaseExitCode). Checkpoints retained. Log: $logPath"
        }
        $retriesUsed++
        $message="Transport paused. Retry $retriesUsed/$TransportRetries in 60 seconds; same inputs, models and checkpoints."
        Write-Host $message
        Add-Content -LiteralPath $logPath -Value $message
        Start-Sleep -Seconds 60
    }
} finally { Pop-Location }
