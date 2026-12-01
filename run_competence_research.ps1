param(
    [ValidateSet('status','test','develop','register','predict','score')]
    [string]$Phase='status'
)
$ErrorActionPreference='Stop'
$pythonExecutable=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) { throw 'Project Python environment is missing.' }
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
Push-Location $PSScriptRoot
try {
    switch ($Phase) {
        'status' { & $pythonExecutable -X utf8 -B audit_competence_study.py }
        'test' { & $pythonExecutable -X utf8 -B -m pytest competence_selection test_prospective_expert_study.py -q -p no:cacheprovider --basetemp tmp/competence_research_tests }
        'develop' { & $pythonExecutable -X utf8 -u -B -m competence_selection.experiment }
        default { & $pythonExecutable -X utf8 -u -B prospective_expert_study.py $Phase }
    }
    if ($LASTEXITCODE -ne 0) { throw "Research phase stopped ($LASTEXITCODE). Inspect the error; completed checkpoints are preserved." }
} finally { Pop-Location }
