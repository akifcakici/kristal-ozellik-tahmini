param(
    [ValidateSet('all','screen','predict','score')]
    [string]$Phase='all',
    [int]$MaxNewEntries=0,
    [string]$PythonPath
)
$ErrorActionPreference='Stop'
if (-not $PythonPath) { $PythonPath=Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Python not found: $PythonPath" }
if ($MaxNewEntries -lt 0 -or ($MaxNewEntries -gt 0 -and $Phase -ne 'screen')) {
    throw 'A bounded candidate budget is supported only for the screen phase.'
}
function Invoke-Phase([string]$Script,[string[]]$Options) {
    $delays=@(20,40,80)
    for ($i=0;$i -le $delays.Count;$i++) {
        & $PythonPath -X utf8 -B (Join-Path $PSScriptRoot $Script) @Options
        $code=$LASTEXITCODE
        if ($code -eq 0) { return }
        if ($code -ne 75 -or $i -ge $delays.Count) { throw "Prospective phase stopped ($code). Checkpoints retained." }
        Write-Host "Archive transport paused. Resuming the same phase in $($delays[$i]) seconds."
        Start-Sleep -Seconds $delays[$i]
    }
}
$env:PYTHONUTF8='1'
$env:PYTHONUNBUFFERED='1'
Push-Location $PSScriptRoot
try {
    if ($Phase -in @('all','screen')) {
        $options=@()
        if ($MaxNewEntries -gt 0) { $options=@('--max-new-entries',"$MaxNewEntries") }
        Invoke-Phase 'screen_router_prospective.py' $options
    }
    if ($Phase -in @('all','predict','score')) {
        Invoke-Phase 'evaluate_router_prospective.py' @($Phase)
    }
} finally { Pop-Location }
