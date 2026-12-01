param([switch]$SkipPreviews)
$ErrorActionPreference = 'Stop'
$PdfRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PdfBasePython = Join-Path $PdfRoot '.venv\Scripts\python.exe'
$PdfPython = Join-Path $PdfRoot '.venv_pdf_report\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $PdfBasePython)) { throw 'Existing Python runtime was not found.' }
Set-Location -LiteralPath $PdfRoot
$env:PYTHONUNBUFFERED = '1'
if (-not (Test-Path -LiteralPath $PdfPython)) {
    & $PdfBasePython -m venv (Join-Path $PdfRoot '.venv_pdf_report')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$PdfReady = Join-Path $PdfRoot '.venv_pdf_report\ready.json'
if (-not (Test-Path -LiteralPath $PdfReady)) {
    Write-Host 'Install PDF/plotting tools in a separate environment. Existing research/model packages stay unchanged.'
    & $PdfPython -m pip install reportlab matplotlib numpy pymupdf
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $PdfPython generate_final_pdf_report.py --check-dependencies
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Set-Content -LiteralPath $PdfReady -Value '{"installed":true}' -Encoding UTF8
}
Write-Host 'Read frozen JSON metrics and locked prediction rows only; no Qwen, embedding, model fitting or new bootstrap.'
$PdfArgs = @('--root',$PdfRoot,'--dpi','400')
if ($SkipPreviews) { $PdfArgs += @('--preview-dpi','0') }
& $PdfPython generate_final_pdf_report.py @PdfArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host (Join-Path $PdfRoot 'Kristal_LLMProp_Router_Raporu.pdf')
