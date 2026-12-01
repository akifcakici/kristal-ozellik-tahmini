param(
    [ValidateSet('check','predict','score','status')][string]$Phase='status',
    [ValidateRange(0,10)][int]$TransportRetries=5
)
$ErrorActionPreference='Stop'
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) { throw 'Project Python environment is missing.' }
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
function Test-EvaluationTransportRetry([int]$Code,[int]$RetriesUsed,[string]$PhaseName,[int]$Limit) {
    return ($Code -eq 75 -and $PhaseName -in @('predict','score') -and $RetriesUsed -lt $Limit)
}
Push-Location $PSScriptRoot
try {
    $logDirectory=Join-Path $PSScriptRoot 'results\project_maintenance'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    $logPath=Join-Path $logDirectory ('fresh_evaluation_'+$Phase+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff')+'.log')
    $retriesUsed=0
    while ($true) {
        try {
            $ErrorActionPreference='Continue'
            & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'gain_confirmation_evaluate.py') $Phase 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath -Append
            $phaseExitCode=$LASTEXITCODE
        } finally { $ErrorActionPreference='Stop' }
        if ($phaseExitCode -eq 0) { break }
        if (-not (Test-EvaluationTransportRetry $phaseExitCode $retriesUsed $Phase $TransportRetries)) {
            throw "Phase stopped ($phaseExitCode). Checkpoints retained. Log: $logPath"
        }
        $retriesUsed++
        $message="Transport paused. Retry $retriesUsed/$TransportRetries in 60 seconds; same model, inputs and checkpoints."
        Write-Host $message
        Add-Content -LiteralPath $logPath -Value $message
        Start-Sleep -Seconds 60
    }
} finally { Pop-Location }
