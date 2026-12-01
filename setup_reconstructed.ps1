$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot
$TaskPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $TaskPython)) {
    $BundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    if (Test-Path -LiteralPath $BundledPython) { & $BundledPython -m venv .venv }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv .venv }
    else { python -m venv .venv }
    if ($LASTEXITCODE -ne 0) { throw "Python ortami olusturulamadi." }
}
& $TaskPython -m pip install -r requirements-reconstructed.txt
if ($LASTEXITCODE -ne 0) { throw "Bagimlilik kurulumu basarisiz." }
& $TaskPython -m textedge_router.bootstrap
if ($LASTEXITCODE -ne 0) { throw "Ornek veri hazirlanamadi." }
