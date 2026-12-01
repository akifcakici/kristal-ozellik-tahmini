$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Proje Python ortami bulunamadi: $python"
}
Set-Location -LiteralPath $root
& $python ".\five_expert_router_ui.py"
