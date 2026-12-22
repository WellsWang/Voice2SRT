# Creates the isolated Python 3.12 environment used for Voice2SRT.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File scripts\setup_m0_env.ps1
#
# IMPORTANT: Python 3.12 must be the official python.org build (includes Tcl/Tk).
# A uv-managed standalone CPython can import tkinter but cannot create a Tk window
# on Windows because its Tcl/Tk script library is missing. If `py -3.12` is not the
# official build, install it once with:
#   winget install --id Python.Python.3.12 --scope user
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required: https://docs.astral.sh/uv/ (winget install astral-sh.uv)"
}

$py312 = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
if (-not $py312 -or -not (Test-Path $py312)) {
    throw "Official Python 3.12 with Tk is required. Install: winget install --id Python.Python.3.12 --scope user"
}
& $py312 -c "import tkinter as tk; r = tk.Tk(); r.withdraw(); r.destroy()"
if ($LASTEXITCODE -ne 0) {
    throw "The selected Python 3.12 cannot create a Tk window (missing Tcl/Tk). Install the official python.org 3.12 build."
}

if (-not (Test-Path ".venv312\Scripts\python.exe")) {
    uv venv --python $py312 .venv312
}
$py = Join-Path $root ".venv312\Scripts\python.exe"

# RTX 5060 Laptop (Blackwell, sm_120) needs a CUDA 12.8+ PyTorch build.
uv pip install --python $py "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128

# Application dependencies (see requirements-m0.lock.txt for the full resolved set).
uv pip install --python $py -r (Join-Path $root "scripts\requirements-m0.txt")

# Install this repository in editable mode without re-resolving dependencies.
uv pip install --python $py --no-deps --no-build-isolation -e $root

& $py -c "import torch, transformers, qwen_asr, tkinter, imageio_ffmpeg; print('python env ready'); print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('ffmpeg', imageio_ffmpeg.get_ffmpeg_exe())"
