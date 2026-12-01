$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
Set-Location -LiteralPath $projectRoot

if (-not (Test-Path -LiteralPath $python)) {
    throw "Once setup.ps1 calistirin."
}

& $python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch kurulumu basarisiz oldu." }
& $python -m pip install "transformers>=4.48,<5" sentencepiece "scikit-learn>=1.5,<2" "gdown>=6,<7"
if ($LASTEXITCODE -ne 0) { throw "LLM-Prop bagimliliklari kurulamadı." }
& $python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if ($LASTEXITCODE -ne 0) { throw "GPU dogrulamasi basarisiz oldu." }
