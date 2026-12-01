param(
    [string]$PythonPath,
    [string]$PdfPythonPath,
    [int]$EmbeddingBatch = 128,
    [int]$HydeBatch = 8,
    [int]$Bootstrap = 2000,
    [switch]$ReportOnly,
    [switch]$SkipPdf
)
$ErrorActionPreference = 'Stop'
$V9Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $V9Root
if (-not $PythonPath) { $PythonPath = Join-Path $ProjectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $PythonPath)) { throw "Existing research Python missing: $PythonPath" }
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Push-Location $ProjectRoot
try {
    if (-not $ReportOnly) {
        Write-Host 'V9: PURE EQUAL QUERY INFORMATION. No CIF/physical feature inputs. No target scaling.'
        Write-Host 'Mask numbers BEFORE stopwords. Reuse LLM-Prop cache only for exactly identical token IDs.'
        Write-Host 'Only genuinely changed query inputs need frozen-weight LLM-Prop refresh; no training.'
        Write-Host 'Fresh masked dense index; real BM25+Dense; explicit Element-Motif Graph; six independent experts.'
        Write-Host 'Strict HyDE uses NEW short masked-only Qwen batches. Keep qwen3:4b running.'
        Write-Host 'Old raw-geometry hypotheses/vectors are NOT reused. This can still take substantial time.'
        Write-Host 'Every phase/chunk/answer/crystal is checkpointed. V7/V8 are read-only historical ablations.'
        foreach ($Phase in @('prepare','train','dev-experts','fit','eval-experts','predict','score')) {
            Write-Host "`n[V9 PHASE] $Phase"
            & $PythonPath -m v9_pure_equal_router.pipeline --phase $Phase --embedding-batch $EmbeddingBatch --hyde-batch $HydeBatch --bootstrap $Bootstrap
            if ($LASTEXITCODE -ne 0) { throw "V9 phase $Phase stopped ($LASTEXITCODE). Completed checkpoints are preserved." }
        }
    }
    if (-not $SkipPdf) {
        if (-not $PdfPythonPath) { $PdfPythonPath = Join-Path $ProjectRoot '.venv_pdf_report\Scripts\python.exe' }
        if (-not (Test-Path -LiteralPath $PdfPythonPath)) {
            $PdfEnv = Join-Path $V9Root '.venv_pdf'
            $PdfPythonPath = Join-Path $PdfEnv 'Scripts\python.exe'
            if (-not (Test-Path -LiteralPath $PdfPythonPath)) {
                & $PythonPath -m venv $PdfEnv
                if ($LASTEXITCODE -ne 0) { throw 'V9 PDF environment creation failed.' }
            }
        }
        & $PdfPythonPath -c 'import reportlab, matplotlib, numpy, fitz'
        if ($LASTEXITCODE -ne 0) {
            # Never alter the existing V7 PDF/research environments.
            $PdfEnv = Join-Path $V9Root '.venv_pdf'
            $PdfPythonPath = Join-Path $PdfEnv 'Scripts\python.exe'
            if (-not (Test-Path -LiteralPath $PdfPythonPath)) {
                & $PythonPath -m venv $PdfEnv
                if ($LASTEXITCODE -ne 0) { throw 'V9 isolated PDF environment creation failed.' }
            }
            & $PdfPythonPath -m pip install -r (Join-Path $V9Root 'requirements-pdf.txt')
            if ($LASTEXITCODE -ne 0) { throw 'PDF package installation failed; evaluation results remain saved.' }
        }
        Write-Host '`n[V9 PDF ONLY] Render completed evaluation; no model/statistics calls.'
        & $PdfPythonPath -m v9_pure_equal_router.report --dpi 300
        if ($LASTEXITCODE -ne 0) { throw 'PDF rendering/QA failed; evaluation and previous reports remain preserved. Use -ReportOnly after repair.' }
    }
    Write-Host (Join-Path $V9Root 'artifacts\evaluation.json')
    Write-Host (Join-Path $V9Root 'Kristal_LLMProp_Router_Raporu.pdf')
} finally { Pop-Location }
