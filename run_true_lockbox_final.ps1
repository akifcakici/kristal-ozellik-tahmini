param([string]$Output)
$ErrorActionPreference = 'Stop'
$TrueLockboxRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$TrueLockboxPython = Join-Path $TrueLockboxRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $TrueLockboxPython)) { throw 'Project Python environment is missing.' }
if (-not $Output) { $Output = Join-Path $TrueLockboxRoot 'results\real_research\true_lockbox_final' }
Set-Location -LiteralPath $TrueLockboxRoot
$env:PYTHONUNBUFFERED = '1'
$env:TEXTEDGE_PUBLICATION_MODE = '1'
$TrueLockboxTemporaryKey = $false
try {
    if (-not (Test-Path -LiteralPath (Join-Path $Output 'labels_manifest.json')) -and
        [string]::IsNullOrWhiteSpace($env:MP_API_KEY)) {
        Write-Host 'Enter your own Materials Project API key locally; it will not be printed or saved.'
        $TrueLockboxSecureKey = Read-Host 'MP API key' -AsSecureString
        $TrueLockboxPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($TrueLockboxSecureKey)
        try { $env:MP_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($TrueLockboxPointer) }
        finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($TrueLockboxPointer)
            $TrueLockboxSecureKey.Dispose()
        }
        $TrueLockboxTemporaryKey = $true
        if ([string]::IsNullOrWhiteSpace($env:MP_API_KEY)) { throw 'A real MP account key is required.' }
    }
    Write-Host 'Frozen final lockbox: 100 standard + 100 composition-OOD + 100 high-atom structural stress.'
    Write-Host 'All previously seen/downloaded inventory IDs are excluded. No refitting or threshold changes.'
    Write-Host 'Input acquisition, prediction, target acquisition and scoring run in separate processes.'
    foreach ($TrueLockboxPhase in @('prepare', 'predict', 'labels', 'score', 'report')) {
        Write-Host ('[phase] ' + $TrueLockboxPhase)
        & $TrueLockboxPython true_lockbox_final.py $TrueLockboxPhase --output $Output
        if ($LASTEXITCODE -eq 3) {
            Write-Warning 'Not enough genuinely new eligible MP inputs. No old row was substituted and no rule was relaxed.'
            Write-Host ('Eligibility details and checkpoints: ' + $Output)
            exit 3
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host ('Final lockbox result: ' + (Join-Path $Output 'evaluation_full_statistics.json'))
    Write-Host ('Updated advisor report: ' + (Join-Path $TrueLockboxRoot 'FRIDAY_ADVISOR_REPORT.md'))
} finally {
    if ($TrueLockboxTemporaryKey) { Remove-Item Env:MP_API_KEY -ErrorAction SilentlyContinue }
}
