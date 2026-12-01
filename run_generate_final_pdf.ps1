param([string]$PythonPath)
$ErrorActionPreference = 'Stop'
if (-not $PythonPath) { $PythonPath = Join-Path $PSScriptRoot '.venv_pdf_report\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "PDF Python not found: $PythonPath" }
$env:PYTHONUTF8 = '1'
& $PythonPath (Join-Path $PSScriptRoot 'generate_crystal_research_report.py')
if ($LASTEXITCODE -ne 0) { throw "PDF generation failed ($LASTEXITCODE). Existing report is preserved." }
