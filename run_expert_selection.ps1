param([switch]$Test)
$ErrorActionPreference='Stop'
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) { throw 'Project Python environment is missing.' }
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
Push-Location $PSScriptRoot
try {
    if ($Test) {
        & $pythonExecutable -X utf8 -B -m pytest expert_selection/test_policy.py -q -p no:cacheprovider --basetemp tmp/expert_selection_tests
    } else {
        & $pythonExecutable -X utf8 -u -B -m expert_selection.experiment
    }
    if ($LASTEXITCODE -ne 0) { throw "Expert selection command stopped ($LASTEXITCODE). Existing checkpoints preserved." }
} finally { Pop-Location }
