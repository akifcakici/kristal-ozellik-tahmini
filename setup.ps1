$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
$env:GRAPHRAG_API_KEY = "ollama"

# Windows may block direct .ps1 execution. In that case run:
# powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1

$pythonCandidates = @(
    (Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"),
    (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
    (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
    "python",
    "py"
)

$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
$basePython = $null
if (Test-Path -LiteralPath $venvPython) {
    $basePython = "existing-venv"
}

function Get-PythonVersion([string]$command, [string[]]$arguments) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    try {
        $version = & $command @arguments 2>$null
        $exitCode = $LASTEXITCODE
    }
    catch {
        $version = $null
        $exitCode = 1
    }
    finally {
        $ErrorActionPreference = $previousPreference
    }
    if ($exitCode -eq 0) {
        return [string]$version
    }
    return $null
}

foreach ($candidate in $pythonCandidates) {
    if ($basePython) { break }
    if ($candidate -in @("py", "python")) {
        if (-not (Get-Command $candidate -ErrorAction SilentlyContinue)) {
            continue
        }
        if ($candidate -eq "py") {
            foreach ($minor in @("3.12", "3.11", "3.13")) {
                $candidateVersion = Get-PythonVersion "py" @(
                    "-$minor",
                    "-c",
                    "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
                )
                if ($candidateVersion -eq $minor) {
                    $basePython = "py -$minor"
                    break
                }
            }
            if ($basePython) { break }
        }
        else {
            $candidateVersion = Get-PythonVersion "python" @(
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
            )
        }
        if ($candidateVersion -in @("3.11", "3.12", "3.13")) {
            $basePython = $candidate
            break
        }
    }
    elseif (Test-Path -LiteralPath $candidate) {
        $candidateVersion = Get-PythonVersion $candidate @(
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
        )
        if ($candidateVersion -in @("3.11", "3.12", "3.13")) {
            $basePython = $candidate
            break
        }
    }
}

function Assert-NativeSuccess([string]$step) {
    if ($LASTEXITCODE -ne 0) {
        throw "$step basarisiz oldu (cikis kodu: $LASTEXITCODE)."
    }
}

if (-not $basePython) {
    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot ".venv\Scripts\python.exe"))) {
        throw "Python 3.11-3.13 bulunamadi. Python 3.10 GraphRAG 3.1 ile uyumlu degildir."
    }
    $basePython = "existing-venv"
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    if ($basePython -like "py -*") {
        $launcherVersion = $basePython.Split(" ")[1]
        & py $launcherVersion -m venv .venv
    }
    elseif ($basePython -eq "python") {
        & python -m venv .venv
    }
    elseif ($basePython -eq "existing-venv") {
        throw "Mevcut sanal ortam bulunamadi; Python 3.11-3.13 kurun."
    }
    else {
        & $basePython -m venv .venv
    }
    Assert-NativeSuccess "Sanal ortam olusturma"
}

$venvVersion = & $venvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Assert-NativeSuccess "Sanal ortam surumunu okuma"
if ($venvVersion -notin @("3.11", "3.12", "3.13")) {
    throw "Mevcut .venv Python $venvVersion kullaniyor. .venv klasorunu yeniden adlandirip setup.ps1'i tekrar calistirin."
}

& $venvPython -m pip install --upgrade pip
Assert-NativeSuccess "pip guncelleme"
& $venvPython -m pip install -r requirements.txt
Assert-NativeSuccess "GraphRAG bagimliliklarini kurma"
& $venvPython -m pip check
Assert-NativeSuccess "Bagimlilik dogrulama"

Write-Host ""
Write-Host "Kurulum tamamlandi. VS Code yorumlayicisi: $venvPython"
Write-Host "Ollama'da qwen3:4b ve embeddinggemma modellerinin kurulu olmasi gerekir."
Write-Host "Baslatmak icin: .\run_graphrag.ps1"
