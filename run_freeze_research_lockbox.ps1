$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

& $Python (Join-Path $Root "freeze_research_lockbox.py")
if ($LASTEXITCODE -ne 0) { throw "Arastirma lockbox protokolu dondurulamadi." }
