param(
    [ValidateSet('prepare','screen','status')][string]$Phase='status',
    [int]$MaxNewEntries=0,
    [ValidateRange(0,10)][int]$TransportRetries=5
)
$ErrorActionPreference='Stop'
if ($MaxNewEntries -lt 0 -or ($MaxNewEntries -gt 0 -and $Phase -ne 'screen')) { throw 'A positive budget is valid only for screen.' }
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
function Test-TransportRetry([int]$Code,[int]$RetriesUsed,[string]$PhaseName,[int]$Budget,[int]$RetryLimit) {
    return ($Code -eq 75 -and $PhaseName -eq 'screen' -and $Budget -eq 0 -and $RetriesUsed -lt $RetryLimit)
}
Push-Location $PSScriptRoot
try {
    $logPath=Join-Path $PSScriptRoot ('results\project_maintenance\fresh_inputs_'+$Phase+'_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff')+'.log')
    $retriesUsed=0
    while ($true) {
        try {
            $ErrorActionPreference='Continue'
            & $pythonExecutable -X utf8 -u -B (Join-Path $PSScriptRoot 'gain_confirmation_inputs.py') $Phase --max-new-entries $MaxNewEntries 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath -Append
            $phaseExitCode=$LASTEXITCODE
        } finally { $ErrorActionPreference='Stop' }
        if ($phaseExitCode -eq 0) { break }
        if (-not (Test-TransportRetry $phaseExitCode $retriesUsed $Phase $MaxNewEntries $TransportRetries)) {
            throw "Phase stopped ($phaseExitCode); checkpoints preserved. Log: $logPath"
        }
        $retriesUsed++
        $message="Transport paused. Retry $retriesUsed/$TransportRetries in 60 seconds; same candidate and checkpoints retained."
        Write-Host $message
        Add-Content -LiteralPath $logPath -Value $message
        Start-Sleep -Seconds 60
    }
} finally { Pop-Location }
