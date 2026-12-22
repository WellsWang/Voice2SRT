# Build the M9 onedir Windows package into dist\Voice2SRT using PyInstaller.
# Run from anywhere: powershell -ExecutionPolicy Bypass -File scripts\build_m9.ps1
# Model weights and user config are NOT included; they live under %LOCALAPPDATA%/%APPDATA%.
param(
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root ".venv312\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Missing .venv312 Python environment. Run scripts\setup_m0_env.ps1 first."
}
try {
    $pyiVersion = & $py -m PyInstaller --version 2>$null
} catch {
    $pyiVersion = $null
}
if (-not $pyiVersion) {
    throw "PyInstaller is not installed in .venv312. Install with: uv pip install --python .venv312\Scripts\python.exe pyinstaller"
}

if ($Clean) {
    Remove-Item (Join-Path $root "dist\Voice2SRT") -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item (Join-Path $root "build\m9") -Recurse -Force -ErrorAction SilentlyContinue
}

$distPath = Join-Path $root "dist"
$workPath = Join-Path $root "build\m9\work"
$specPath = Join-Path $root "build\m9\spec"

& $py -m PyInstaller `
    --noconfirm --clean --onedir --windowed `
    --name Voice2SRT `
    --distpath $distPath `
    --workpath $workPath `
    --specpath $specPath `
    --paths $root `
    --add-data "$root\resources;resources" `
    --collect-all qwen_asr `
    --collect-all imageio_ffmpeg `
    --collect-all nagisa `
    --hidden-import onnxruntime `
    --hidden-import soundfile `
    --hidden-import librosa `
    --hidden-import soynlp `
    --hidden-import nagisa `
    --hidden-import six `
    --exclude-module av `
    --exclude-module numba `
    --exclude-module llvmlite `
    --exclude-module pandas `
    --exclude-module torchaudio `
    (Join-Path $root "main.py")
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$exe = Join-Path $distPath "Voice2SRT\Voice2SRT.exe"
if (-not (Test-Path $exe)) {
    throw "Packaged executable not found: $exe"
}
Write-Host "Built: $exe"
