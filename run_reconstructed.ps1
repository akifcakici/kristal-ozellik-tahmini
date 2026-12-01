param([switch]$Test)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$TaskPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Set-Location -LiteralPath $ProjectRoot
if (-not (Test-Path -LiteralPath $TaskPython)) { throw "Proje Python ortami eksik; setup_reconstructed.ps1 calistirin." }
& $TaskPython -m textedge_router.demo
if ($LASTEXITCODE -ne 0) { throw "Ornek deney basarisiz." }
if ($Test) {
    & $TaskPython -m pytest -q -ra --junitxml=results/demo/test-results.xml
    if ($LASTEXITCODE -ne 0) { throw "Testler basarisiz." }
}
