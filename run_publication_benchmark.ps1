param(
    [switch]$Install,
    [string]$Candidates,
    [string]$Labels,
    [string]$SourceManifest,
    [string]$Output,
    [int]$Standard = 1000,
    [int]$OOD = 500,
    [int]$Stress = 500,
    [int]$Bootstrap = 2000,
    [int]$Permutations = 2000,
    [int]$Seed = 731
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$PublicationRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PublicationPython = Join-Path $PublicationRoot '.venv\Scripts\python.exe'
Set-Location -LiteralPath $PublicationRoot
if (-not (Test-Path -LiteralPath $PublicationPython)) { throw 'Project Python environment is missing.' }
function Invoke-PublicationPython {
    & $PublicationPython @args
    if ($LASTEXITCODE -eq 3) {
        Write-Warning 'Bilimsel uygunluk kosullari saglanamadi. Ayrintilar eligibility_report.json dosyasinda. Kurallar gevsetilmedi; mevcut onbellekler korundu.'
        exit 3
    }
    if ($LASTEXITCODE -ne 0) { throw 'Publication phase stopped. Preserve the audit report and all caches; no automatic relaxation will be applied.' }
}
if ($Install) { Invoke-PublicationPython -m pip install -r requirements-publication.txt }
$PublicationArgs = @('--standard', "$Standard", '--ood', "$OOD", '--stress', "$Stress",
    '--bootstrap', "$Bootstrap", '--permutations', "$Permutations", '--seed', "$Seed")
if ($Candidates) { $PublicationArgs += @('--candidates', $Candidates) }
if ($Labels) { $PublicationArgs += @('--labels', $Labels) }
if ($SourceManifest) { $PublicationArgs += @('--source-manifest', $SourceManifest) }
if ($Output) { $PublicationArgs += @('--output', $Output) }
Write-Host '[1/4] Strict exposure and structure audit; freeze new blind cohorts.'
Write-Host 'Insufficient genuinely unused inputs will stop this phase with eligibility_report.json.'
Invoke-PublicationPython publication_benchmark.py prepare @PublicationArgs
Write-Host '[2/4] Freeze validation-only ablation controls. The full v3 model is not refit.'
Invoke-PublicationPython publication_benchmark.py controls @PublicationArgs
Write-Host '[3/4] Real cached LLM-Prop / dense / graph / qwen3:4b inference. No test labels are loaded.'
Invoke-PublicationPython publication_benchmark.py predict @PublicationArgs
Write-Host '[4/4] Separate scoring process: open labels after ALL predictions are frozen.'
Invoke-PublicationPython publication_benchmark.py score @PublicationArgs
if ($Output) { $PublicationOutput = $Output } else { $PublicationOutput = Join-Path $PublicationRoot 'results\real_research\publication_benchmark' }
Write-Host ('Results and paper tables: ' + $PublicationOutput)
