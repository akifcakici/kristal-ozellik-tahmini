param([string]$Output, [int]$Bootstrap = 2000, [switch]$ReportOnly)
$ErrorActionPreference = 'Stop'
$FinalRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$FinalPython = Join-Path $FinalRoot '.venv\Scripts\python.exe'
$FinalPdfPython = Join-Path $FinalRoot '.venv_pdf_report\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $FinalPython)) { throw 'Existing project Python environment is missing.' }
if (-not $Output) { $Output = Join-Path $FinalRoot 'results\real_research\final_complete_v7' }
Set-Location -LiteralPath $FinalRoot
$env:PYTHONUNBUFFERED = '1'
Write-Host 'V7: preserve all V6/structure/Qwen/dense/LLM-Prop caches. No acquisition, LLM inference or index building.'
Write-Host 'Volume: frozen V6 with development-only clipping. Electronics: local selective intensive-property experts.'
Write-Host 'All rule/model choices use validation/guard only; all measured gains and regressions are reported.'
$FinalPhases = @('prepare', 'fit', 'predict', 'score', 'report')
if ($ReportOnly) { $FinalPhases = @('report') }
foreach ($FinalPhase in $FinalPhases) {
    Write-Host ('[phase] ' + $FinalPhase)
    & $FinalPython (Join-Path $FinalRoot 'final_complete_v7.py') --phase $FinalPhase --output $Output --bootstrap $Bootstrap
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not (Test-Path -LiteralPath $FinalPdfPython)) {
    & $FinalPython -m venv (Join-Path $FinalRoot '.venv_pdf_report')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$FinalPdfProbe = @'
import sys
try:
    import reportlab, matplotlib, numpy, fitz
except ImportError:
    sys.exit(2)
'@
& $FinalPdfPython -c $FinalPdfProbe
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Install PDF tools in the isolated report environment; research packages stay unchanged.'
    & $FinalPdfPython -m pip install reportlab matplotlib numpy pymupdf
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host '[PDF] Render measured V7 results; black text, matte figures, no headers/footers/page numbers.'
& $FinalPdfPython (Join-Path $FinalRoot 'final_v7_pdf.py') --results $Output --dpi 400
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host ('Complete: ' + (Join-Path $Output 'evaluation.json'))
Write-Host ('PDF: ' + (Join-Path $FinalRoot 'Kristal_LLMProp_Router_Raporu.pdf'))
