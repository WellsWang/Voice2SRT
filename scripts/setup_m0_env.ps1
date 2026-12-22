# Creates the isolated Python 3.12 environment used for Voice2SRT (M0 baseline).
# Run from anywhere: powershell -ExecutionPolicy Bypass -File scripts\setup_m0_env.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required: https://docs.astral.sh/uv/ (winget install astral-sh.uv)"
}

uv python install 3.12
if (-not (Test-Path ".venv312\Scripts\python.exe")) {
    uv venv --python 3.12 .venv312
}

$py = Join-Path $root ".venv312\Scripts\python.exe"

# RTX 5060 Laptop (Blackwell, sm_120) needs a CUDA 12.8+ PyTorch build.
uv pip install --python $py "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128

# Application dependencies (see requirements-m0.lock.txt for the full resolved set).
uv pip install --python $py -r (Join-Path $root "scripts\requirements-m0.txt")

& $py -c "import torch, transformers, qwen_asr, tkinter, imageio_ffmpeg; print('python env ready'); print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('ffmpeg', imageio_ffmpeg.get_ffmpeg_exe())"
