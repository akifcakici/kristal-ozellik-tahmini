param(
    [switch]$RunBenchmark,
    [int]$MaxNew = 20000,
    [string]$DataOutput,
    [string]$BenchmarkOutput
)
$ErrorActionPreference = 'Stop'
$FreshRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$FreshPython = Join-Path $FreshRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $FreshPython)) { throw 'Project Python environment is missing.' }
if (-not $DataOutput) { $DataOutput = Join-Path $FreshRoot 'data\materials_project_publication' }
if (-not $BenchmarkOutput) { $BenchmarkOutput = Join-Path $FreshRoot 'results\real_research\publication_benchmark_mp_fresh' }
Set-Location -LiteralPath $FreshRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$FreshTemporaryKey = $false
try {
    $FreshManifest = Join-Path $DataOutput 'source_manifest.json'
    if (-not (Test-Path -LiteralPath $FreshManifest) -and [string]::IsNullOrWhiteSpace($env:MP_API_KEY)) {
        Write-Host 'Materials Project API key: https://next-gen.materialsproject.org/dashboard'
        Write-Host 'Enter your own key locally. It will not be printed or saved by this script.'
        $FreshSecureKey = Read-Host 'MP API key' -AsSecureString
        $FreshKeyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($FreshSecureKey)
        try { $env:MP_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($FreshKeyPointer) }
        finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($FreshKeyPointer)
            $FreshSecureKey.Dispose()
        }
        $FreshTemporaryKey = $true
        if ([string]::IsNullOrWhiteSpace($env:MP_API_KEY)) { throw 'A real MP account key is required to download new data.' }
    }
    Write-Host '[A] Acquire real records; reuse committed API pages and records. Existing model caches stay intact.'
    & $FreshPython collect_mp_publication.py --output $DataOutput --max-new $MaxNew
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $FreshArgs = @('--candidates', (Join-Path $DataOutput 'candidates.csv'),
        '--labels', (Join-Path $DataOutput 'labels.csv'), '--source-manifest', $FreshManifest,
        '--output', $BenchmarkOutput, '--standard', '1000', '--ood', '500', '--stress', '500',
        '--bootstrap', '2000', '--permutations', '2000', '--seed', '731')
    Write-Host '[B] Unchanged strict exposure/structure audit. No ground-truth/error-based cohort selection.'
    & $FreshPython publication_benchmark.py prepare @FreshArgs
    if ($LASTEXITCODE -eq 3) {
        Write-Warning 'Not enough eligible independent inputs. Preserve the report; no rule or cohort was relaxed.'
        Write-Host (Join-Path $BenchmarkOutput 'eligibility_report.json')
        exit 3
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($RunBenchmark) {
        foreach ($FreshPhase in @('controls', 'predict', 'score')) {
            Write-Host ('[C] Frozen publication phase: ' + $FreshPhase)
            if ($FreshPhase -eq 'score') {
                & $FreshPython publication_score_resume.py --output $BenchmarkOutput
            } else {
                & $FreshPython publication_benchmark.py $FreshPhase @FreshArgs
            }
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        Write-Host ('Complete: ' + (Join-Path $BenchmarkOutput 'evaluation.json'))
    } else {
        Write-Host 'Cohort preparation completed. No new LLM/embedding inference was launched.'
        Write-Host ('Review: ' + (Join-Path $BenchmarkOutput 'eligibility_report.json'))
        Write-Host 'The same command with -RunBenchmark resumes this snapshot and runs the frozen evaluation.'
    }
} finally {
    if ($FreshTemporaryKey) { Remove-Item Env:MP_API_KEY -ErrorAction SilentlyContinue }
}
