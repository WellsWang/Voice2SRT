# One-click development environment setup for Voice2SRT on Windows.
#
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_dev_env.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_dev_env.ps1 -Recreate -RunTests
#
# What it does:
#   1. Ensures `uv` and an official python.org Python 3.12 (with working Tcl/Tk)
#      are available. If missing and winget is available, installs them for the
#      current user (unless -SkipPrerequisiteInstall is passed).
#   2. Creates/reuses the isolated virtual environment `.venv312`.
#   3. Installs PyTorch 2.9.1+cu128 (torch/torchaudio), runtime dependencies,
#      pytest, PyInstaller 6.22.3 and this repository in editable mode.
#   4. Verifies key imports, Tk, and CUDA availability.
param(
    [switch]$Recreate,
    [switch]$SkipPrerequisiteInstall,
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message"
}

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd -and $cmd.Source) { return $cmd.Source }
    $known = @(
        (Join-Path $env:USERPROFILE ".local\bin\uv.exe"),
        (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe")
    )
    foreach ($path in $known) {
        if ($path -and (Test-Path $path)) { return $path }
    }
    return $null
}

function Test-Python312WithTk([string]$Exe) {
    if (-not $Exe -or -not (Test-Path $Exe)) { return $false }
    & $Exe -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" 2>$null
    if ($LASTEXITCODE -ne 0) { return $false }
    & $Exe -c "import tkinter as tk; r = tk.Tk(); r.withdraw(); r.destroy()" 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Find-Python312 {
    $candidates = New-Object System.Collections.Generic.List[string]
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $out = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) {
            $candidates.Add((($out | Select-Object -First 1).ToString().Trim()))
        }
    }
    $candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"))
    $candidates.Add((Join-Path $env:ProgramFiles "Python312\python.exe"))
    $candidates.Add("C:\Python312\python.exe")
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($pythonCmd -and $pythonCmd.Source) { $candidates.Add($pythonCmd.Source) }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-Python312WithTk $candidate) { return $candidate }
    }
    return $null
}

Write-Step "Checking prerequisites (uv, official Python 3.12 with Tk)"
$uv = Find-Uv
$winget = Get-Command winget -ErrorAction SilentlyContinue | Select-Object -First 1

if (-not $uv) {
    if ($SkipPrerequisiteInstall -or -not $winget) {
        throw "uv is required. Install from https://docs.astral.sh/uv/ (or run winget install --id astral-sh.uv --scope user) and rerun."
    }
    Write-Host "uv not found; installing with winget (current user)..."
    & winget install --id astral-sh.uv --scope user --silent --accept-package-agreements --accept-source-agreements
    $uv = Find-Uv
    if (-not $uv) { throw "uv installation failed or uv.exe not found in PATH/%USERPROFILE%\.local\bin." }
}
Write-Host "uv: $uv"

$py312 = Find-Python312
if (-not $py312) {
    if ($SkipPrerequisiteInstall -or -not $winget) {
        throw "Official python.org Python 3.12 with Tcl/Tk is required. Install with: winget install --id Python.Python.312 --scope user"
    }
    Write-Host "Python 3.12 with Tk not found; installing official Python 3.12 with winget (current user)..."
    & winget install --id Python.Python.312 --scope user --silent --accept-package-agreements --accept-source-agreements
    $py312 = Find-Python312
    if (-not $py312) {
        throw "Python 3.12 installation finished but no official Python 3.12 with working Tk was found. Reopen the terminal or run: winget install --id Python.Python.312 --scope user"
    }
}
Write-Host "Python 3.12 (Tk OK): $py312"

Write-Step "Preparing virtual environment .venv312"
$venvDir = Join-Path $root ".venv312"
$py = Join-Path $venvDir "Scripts\python.exe"
if ($Recreate -and (Test-Path $venvDir)) {
    Write-Host "Removing existing .venv312 (-Recreate)..."
    Remove-Item $venvDir -Recurse -Force
}
if (-not (Test-Path $py)) {
    & $uv venv --python $py312 $venvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv312." }
} else {
    & $py -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Existing .venv312 is not Python 3.12. Re-run with -Recreate."
    }
}
Write-Host "Virtual environment: $venvDir"

Write-Step "Installing PyTorch 2.9.1 + CUDA 12.8 wheels (torch/torchaudio)"
& $uv pip install --python $py "torch==2.9.1" "torchaudio==2.9.1" --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }

Write-Step "Installing runtime and test dependencies (scripts/requirements-m0.txt)"
& $uv pip install --python $py -r (Join-Path $root "scripts\requirements-m0.txt")
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

Write-Step "Installing PyInstaller 6.22.3 (packaging)"
& $uv pip install --python $py "pyinstaller==6.22.3"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller installation failed." }

Write-Step "Installing Voice2SRT in editable mode"
& $uv pip install --python $py --no-deps --no-build-isolation -e $root
if ($LASTEXITCODE -ne 0) { throw "Editable installation failed." }

Write-Step "Verifying imports and runtime"
& $py -X utf8 -c @"
import sys
import torch, torchaudio, transformers, qwen_asr, onnxruntime, imageio_ffmpeg, psutil, modelscope, pytest, PyInstaller
import tkinter as tk
print('python:', sys.version.split()[0])
print('torch:', torch.__version__, '| cuda build:', torch.version.cuda, '| cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0), '| cudnn:', torch.backends.cudnn.version())
print('transformers:', transformers.__version__)
print('onnxruntime:', onnxruntime.__version__)
print('PyInstaller:', PyInstaller.__version__)
print('pytest:', pytest.__version__)
print('ffmpeg:', imageio_ffmpeg.get_ffmpeg_exe())
"@
if ($LASTEXITCODE -ne 0) { throw "Environment verification failed." }

& $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "CUDA is not available in this environment. Voice2SRT can start, but real GPU transcription requires a compatible NVIDIA GPU/driver (CUDA 12.8 wheels)."
}

if ($RunTests) {
    Write-Step "Running non-GPU test suite"
    & $py -m pytest -m "not gpu" -q
    if ($LASTEXITCODE -ne 0) { throw "Non-GPU tests failed." }
}

Write-Step "Development environment is ready"
Write-Host "Start app:     .\.venv312\Scripts\python.exe main.py"
Write-Host "Run tests:     .\.venv312\Scripts\python.exe -m pytest -m ""not gpu"" -q"
Write-Host "Build full:    powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean"
Write-Host "Build lite:    powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1 -Clean -ExternalCuda"
