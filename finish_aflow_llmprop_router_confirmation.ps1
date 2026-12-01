param([int]$ActiveProcessId = 0)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$driver = Join-Path $PSScriptRoot 'aflow_llmprop_router_confirmation.py'
$audit = Join-Path $PSScriptRoot 'verify_aflow_llmprop_router_confirmation.py'
$out = Join-Path $PSScriptRoot 'safe_router_followup\aflow_rest_study\llmprop_router_confirmation'
$eval = Join-Path $out 'evaluation.json'
$initial = Join-Path $out 'execution.log'
$continuation = Join-Path $out 'completion.log'
$env:PYTHONUNBUFFERED = '1'
Push-Location $PSScriptRoot
try {
    if ($ActiveProcessId -gt 0) {
        Wait-Process -Id $ActiveProcessId -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path -LiteralPath $eval)) {
        if (-not (Test-Path -LiteralPath $initial)) { throw 'Initial run has no log.' }
        $tail = (Get-Content -LiteralPath $initial -Tail 12) -join "`n"
        if ($tail -notmatch '\[AFLOW transport paused\]') {
            throw 'The initial run did not reach scoring; inspect its last error before resuming.'
        }
        foreach ($delay in @(30,60,120)) {
            Start-Sleep -Seconds $delay
            $ErrorActionPreference = 'Continue'
            try {
                & $python -X utf8 -B $driver all 2>&1 | Tee-Object -FilePath $continuation -Append
                $code = $LASTEXITCODE
            } finally { $ErrorActionPreference = 'Stop' }
            if ($code -eq 0) { break }
            if ($code -ne 75) { throw "Comparison stopped ($code); no automatic retry of scientific errors." }
        }
    }
    if (-not (Test-Path -LiteralPath $eval)) { throw 'No complete evaluation; inspect the continuation log.' }
    & $python -X utf8 -B $audit 2>&1 | Tee-Object -FilePath (Join-Path $out 'independent_audit.log')
    if ($LASTEXITCODE -ne 0) { throw "Independent audit failed ($LASTEXITCODE)." }
} finally {
    Pop-Location
}
