param(
    [ValidateSet('prepare','screen','predict','score','all','status')][string]$Phase='status',
    [ValidateRange(0,100000)][int]$MaxNewEntries=0,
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
    $logPath=Join-Path $logDirectory ('directness_confirmation_'+$Phase+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff')+'.log')
    $retry=0
    while ($true) {
        try {
            $ErrorActionPreference='Continue'
            & $pythonExecutable -X utf8 -u -B -m crystal_system.confirmation $Phase --max-new-entries $MaxNewEntries 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath -Append
            $phaseExitCode=$LASTEXITCODE
        } finally { $ErrorActionPreference='Stop' }
        if ($phaseExitCode -eq 0) { break }
        if ($phaseExitCode -ne 75 -or $Phase -notin @('screen','score','all') -or $MaxNewEntries -gt 0 -or $retry -ge $TransportRetries) {
            throw "Phase stopped ($phaseExitCode). Checkpoints retained. Log: $logPath"
        }
        $retry++
        Write-Host "Transport paused. Retry $retry/$TransportRetries in 60 seconds."
        Start-Sleep -Seconds 60
    }
} finally { Pop-Location }
