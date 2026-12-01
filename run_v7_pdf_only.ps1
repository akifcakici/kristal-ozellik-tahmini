param(
    [string]$Results,
    [string]$Destination,
    [switch]$SkipPreviews
)
$ErrorActionPreference = 'Stop'
$PdfOnlyRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PdfOnlyBasePython = Join-Path $PdfOnlyRoot '.venv\Scripts\python.exe'
$PdfOnlyPython = Join-Path $PdfOnlyRoot '.venv_pdf_report\Scripts\python.exe'
if (-not $Results) { $Results = Join-Path $PdfOnlyRoot 'results\real_research\final_complete_v7' }
if (-not (Test-Path -LiteralPath (Join-Path $Results 'evaluation.json'))) { throw 'Completed evaluation.json is missing.' }
Set-Location -LiteralPath $PdfOnlyRoot
$env:PYTHONUNBUFFERED = '1'
if (-not (Test-Path -LiteralPath $PdfOnlyPython)) {
    if (-not (Test-Path -LiteralPath $PdfOnlyBasePython)) { throw 'Existing Python runtime is missing.' }
    & $PdfOnlyBasePython -m venv (Join-Path $PdfOnlyRoot '.venv_pdf_report')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$PdfOnlyProbe = @'
import sys
try:
    import reportlab, matplotlib, numpy, fitz
except ImportError:
    sys.exit(2)
'@
& $PdfOnlyPython -c $PdfOnlyProbe
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Install PDF tools only in the isolated PDF environment; research packages remain unchanged.'
    & $PdfOnlyPython -m pip install reportlab matplotlib numpy pymupdf
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host 'PDF ONLY: read completed evaluation.json and redraw 27 pages. No models, fitting, scoring or bootstrap.'
$PdfOnlyArgs = @('--results',$Results,'--dpi','400','--preview-dpi','90')
if ($SkipPreviews) { $PdfOnlyArgs = @('--results',$Results,'--dpi','400','--preview-dpi','0') }
if ($Destination) { $PdfOnlyArgs += @('--output',$Destination) }
& $PdfOnlyPython (Join-Path $PdfOnlyRoot 'final_v7_pdf.py') @PdfOnlyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($Destination) { Write-Host $Destination } else { Write-Host (Join-Path $PdfOnlyRoot 'Kristal_LLMProp_Router_Raporu.pdf') }
