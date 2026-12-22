"""External GPU runtime detection/registration for the lite package variant.

The full Voice2SRT package bundles all CUDA/cuDNN DLLs inside
``_internal/torch/lib``. The lite package keeps PyTorch's own core DLLs but
ships without the CUDA/cuDNN runtime DLLs; at runtime the exact matching
runtime pack (CUDA 12.8 + cuDNN 9.10.x) must be supplied either:

* in ``%LOCALAPPDATA%\\Voice2SRT\\runtimes\\cuda12.8-cudnn9``;
* in a ``Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9`` folder next to the app folder;
* via ``cuda_runtime_dir`` in ``%APPDATA%\\Voice2SRT\\settings.toml``;
* via ``VOICE2SRT_CUDA_DIR`` (one or more directories separated by ``os.pathsep``);
* from an existing global CUDA 12.8 Toolkit + cuDNN 9 installation
  (``CUDA_PATH`` / standard NVIDIA Toolkit directory).

Detection never imports torch and never modifies system PATH permanently.
External directories are registered with ``os.add_dll_directory`` and the
child-process environment before torch is imported.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

RUNTIME_ID = "cuda12.8-cudnn9"
RUNTIME_DISPLAY_NAME = "CUDA 12.8 + cuDNN 9.10.x"
RUNTIME_PACK_FOLDER = "Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9"
RUNTIME_ENV_VAR = "VOICE2SRT_CUDA_DIR"
TORCH_BUILD = "2.9.1+cu128"
MANIFEST_FILENAME = "runtime_manifest.json"

# CUDA/cuDNN DLLs shipped in the full package's torch/lib but externalized in
# the lite package. All were observed as loaded by a real 1.7B ASR/alignment run.
REQUIRED_EXTERNAL_DLLS: tuple[str, ...] = (
    "cublas64_12.dll",
    "cublasLt64_12.dll",
    "cudart64_12.dll",
    "cudnn64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_ops64_9.dll",
    "cufft64_11.dll",
    "cufftw64_11.dll",
    "cupti64_2025.1.1.dll",
    "curand64_10.dll",
    "cusolver64_11.dll",
    "cusolverMg64_11.dll",
    "cusparse64_12.dll",
    "nvJitLink_120_0.dll",
    "nvperf_host.dll",
    "nvrtc-builtins64_128.dll",
    "nvrtc64_120_0.alt.dll",
    "nvrtc64_120_0.dll",
    "nvToolsExt64_1.dll",
)

# Do not unload registered DLL directories for the life of the process.
_DLL_DIR_HANDLES: list[object] = []


@dataclass(frozen=True)
class CudaRuntimeStatus:
    """Result of checking the bundled or external CUDA/cuDNN runtime."""

    ready: bool
    source: str  # "bundled" | "external" | "missing" | "driver_missing"
    runtime_dirs: tuple[Path, ...] = ()
    missing_dlls: tuple[str, ...] = ()
    driver_available: bool = True
    message: str = ""
    checked_dirs: tuple[Path, ...] = ()


def _normalize_dirs(value: str | os.PathLike[str] | None) -> tuple[Path, ...]:
    if value is None:
        return ()
    text = str(value).strip()
    if not text:
        return ()
    parts = [part.strip().strip('"') for part in text.split(os.pathsep)]
    result: list[Path] = []
    for part in parts:
        if part:
            path = Path(part)
            if path not in result:
                result.append(path)
    return tuple(result)


def torch_lib_dir() -> Path:
    """Directory holding torch's DLLs in source mode or a PyInstaller build."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        return base / "torch" / "lib"
    spec = importlib.util.find_spec("torch")
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parent / "lib"
    return Path(__file__).resolve().parents[1] / ".venv312" / "Lib" / "site-packages" / "torch" / "lib"


def _dll_names(directory: Path) -> set[str]:
    try:
        return {entry.name.lower() for entry in directory.iterdir() if entry.is_file()}
    except OSError:
        return set()


def is_nvidia_driver_available() -> bool:
    """Check the globally installed NVIDIA display driver (nvcuda.dll)."""
    if os.name != "nt":
        return bool(shutil.which("nvidia-smi"))
    try:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            return bool(shutil.which("nvidia-smi"))
        win_dll("nvcuda.dll")
        return True
    except OSError:
        return bool(shutil.which("nvidia-smi"))


def default_local_runtime_dir() -> Path:
    local_root = os.environ.get("LOCALAPPDATA")
    if local_root:
        base = Path(local_root)
    else:
        base = Path.home() / "AppData" / "Local"
    return base / "Voice2SRT" / "runtimes" / RUNTIME_ID


def _app_roots() -> list[Path]:
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).resolve()
        return [exe.parent, exe.parent.parent]
    return [Path(__file__).resolve().parents[1]]


def _global_cuda_groups() -> list[tuple[Path, ...]]:
    groups: list[tuple[Path, ...]] = []
    cuda_bins: list[Path] = []
    for name in ("CUDA_PATH", "CUDA_PATH_V12_8"):
        value = os.environ.get(name)
        if value:
            root = Path(value)
            for candidate in (root / "bin", root):
                if candidate not in cuda_bins:
                    cuda_bins.append(candidate)
    default_toolkit = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8")
    for candidate in (default_toolkit / "bin", default_toolkit):
        if candidate not in cuda_bins:
            cuda_bins.append(candidate)

    cudnn_bins: list[Path] = []
    for name in ("CUDNN_PATH", "CUDNN_HOME", "CUDNN_ROOT"):
        value = os.environ.get(name)
        if value:
            root = Path(value)
            for candidate in (root / "bin", root):
                if candidate not in cudnn_bins:
                    cudnn_bins.append(candidate)
    program_files = Path(r"C:\Program Files\NVIDIA\CUDNN")
    if program_files.is_dir():
        try:
            for version_dir in sorted(program_files.glob("v9*"), reverse=True):
                for candidate in (version_dir / "bin", version_dir):
                    if candidate not in cudnn_bins:
                        cudnn_bins.append(candidate)
        except OSError:
            pass

    for cuda_bin in cuda_bins:
        if cuda_bin.is_dir():
            # cuDNN may have been copied into the toolkit bin directory or
            # installed into a separate cuDNN directory.
            for cudnn_bin in [cuda_bin, *cudnn_bins]:
                if cudnn_bin.is_dir():
                    group = (cuda_bin,) if cudnn_bin == cuda_bin else (cuda_bin, cudnn_bin)
                    if group not in groups:
                        groups.append(group)
    return groups


def candidate_runtime_groups(
    configured_dir: str | os.PathLike[str] | None = None,
) -> list[tuple[Path, ...]]:
    """Ordered candidate runtime directory groups (a group may have 2 dirs)."""
    groups: list[tuple[Path, ...]] = []
    seen: set[tuple[Path, ...]] = set()

    def add(paths: tuple[Path, ...]) -> None:
        resolved: list[Path] = []
        for path in paths:
            try:
                normalized = path.resolve()
            except OSError:
                normalized = path
            if normalized not in resolved:
                resolved.append(normalized)
        key = tuple(resolved)
        if key and key not in seen:
            seen.add(key)
            groups.append(key)

    for path in _normalize_dirs(configured_dir):
        add((path,))
    for path in _normalize_dirs(os.environ.get(RUNTIME_ENV_VAR)):
        add((path,))
    add((default_local_runtime_dir(),))
    local_root = default_local_runtime_dir().parent
    add((local_root / RUNTIME_PACK_FOLDER,))
    for root in _app_roots():
        add((root / RUNTIME_PACK_FOLDER,))
        add((root / "runtime" / RUNTIME_ID,))
    for group in _global_cuda_groups():
        add(group)
    return groups


def _check_manifest(directory: Path, required: tuple[str, ...]) -> tuple[bool, str | None, tuple[str, ...]]:
    manifest_path = directory / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return True, None, ()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"运行库清单无法读取：{exc}", ()
    if not isinstance(data, dict):
        return False, "运行库清单格式无效", ()
    if data.get("runtime_id") != RUNTIME_ID:
        return (
            False,
            f"运行库版本不匹配：需要 {RUNTIME_ID}，清单为 {data.get('runtime_id')!r}",
            (),
        )
    files = data.get("files")
    if not isinstance(files, list):
        return True, None, ()
    manifest_sizes: dict[str, int] = {}
    for item in files:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            size = item.get("size")
            if isinstance(size, int) and not isinstance(size, bool):
                manifest_sizes[item["name"].lower()] = size
    missing: list[str] = []
    for name in required:
        target = directory / name
        if not target.is_file():
            missing.append(name)
            continue
        expected_size = manifest_sizes.get(name.lower())
        if expected_size is not None:
            try:
                if target.stat().st_size != expected_size:
                    missing.append(name)
            except OSError:
                missing.append(name)
    return not missing, None, tuple(missing)


def _group_complete(group: tuple[Path, ...]) -> tuple[bool, tuple[str, ...], str | None]:
    existing = [directory for directory in group if directory.is_dir()]
    if not existing:
        return False, REQUIRED_EXTERNAL_DLLS, None
    available: set[str] = set()
    for directory in existing:
        available |= _dll_names(directory)
    missing = tuple(name for name in REQUIRED_EXTERNAL_DLLS if name.lower() not in available)
    if len(existing) == 1:
        ok_manifest, reason, _ = _check_manifest(existing[0], REQUIRED_EXTERNAL_DLLS)
        if not ok_manifest:
            return False, missing, reason
    return not missing, missing, None


def _build_missing_message(
    *,
    driver_available: bool,
    missing: tuple[str, ...],
    reason: str | None,
    checked: tuple[Path, ...],
) -> str:
    lines: list[str] = []
    if not driver_available:
        lines.append("未检测到 NVIDIA 显卡驱动（nvcuda.dll）。请安装或更新支持 CUDA 12.8 的 NVIDIA 驱动（建议 570 系列或更新）。")
    lines.append(
        f"缺少 GPU 运行库：需要 {RUNTIME_DISPLAY_NAME}（PyTorch {TORCH_BUILD}，轻量版未内置 CUDA/cuDNN DLL）。"
    )
    if reason:
        lines.append(f"检测到的问题：{reason}")
    local_dir = default_local_runtime_dir()
    sibling = _app_roots()[1] / RUNTIME_PACK_FOLDER if len(_app_roots()) > 1 else _app_roots()[0] / RUNTIME_PACK_FOLDER
    lines.extend(
        [
            "请将 GPU 运行库包解压/放置到以下任一位置后重试：",
            f"  1. {local_dir}",
            f"  2. {sibling}（与程序文件夹同级）",
            "也可以在 %APPDATA%\\Voice2SRT\\settings.toml 中设置：",
            f"  cuda_runtime_dir = \"D:\\\\path\\\\to\\\\{RUNTIME_PACK_FOLDER}\"",
            f"或设置环境变量 {RUNTIME_ENV_VAR} 指向运行库目录。",
            "如果已安装匹配的全局 CUDA 12.8 + cuDNN 9，也可设置 CUDA_PATH / CUDNN_PATH。",
            "或改用完整版 Voice2SRT.exe（已内置 GPU 运行库，开箱即用）。",
        ]
    )
    if missing:
        shown = "、".join(missing[:8])
        more = f" 等共 {len(missing)} 个" if len(missing) > 8 else ""
        lines.append(f"缺失文件：{shown}{more}")
    if checked:
        lines.append("已检查目录：" + "；".join(str(path) for path in checked[:4]))
    return "\n".join(lines)


def detect_cuda_runtime(
    configured_dir: str | os.PathLike[str] | None = None,
    *,
    driver_check=None,
) -> CudaRuntimeStatus:
    """Detect bundled or external CUDA/cuDNN runtime without importing torch."""
    torch_lib = torch_lib_dir()
    if len(_dll_names(torch_lib) & {name.lower() for name in REQUIRED_EXTERNAL_DLLS}) == len(REQUIRED_EXTERNAL_DLLS):
        return CudaRuntimeStatus(
            ready=True,
            source="bundled",
            runtime_dirs=(torch_lib,),
            message="GPU 运行库已内置于安装包。",
        )

    check_driver = driver_check if driver_check is not None else is_nvidia_driver_available
    driver_available = bool(check_driver())

    groups = candidate_runtime_groups(configured_dir)
    checked_dirs: list[Path] = []
    best_missing: tuple[str, ...] = REQUIRED_EXTERNAL_DLLS
    best_reason: str | None = None
    for group in groups:
        if not any(directory.is_dir() for directory in group):
            continue
        complete, missing, reason = _group_complete(group)
        for directory in group:
            if directory not in checked_dirs:
                checked_dirs.append(directory)
        if complete:
            if not driver_available:
                return CudaRuntimeStatus(
                    ready=False,
                    source="driver_missing",
                    runtime_dirs=group,
                    missing_dlls=(),
                    driver_available=False,
                    message=_build_missing_message(
                        driver_available=False,
                        missing=(),
                        reason=None,
                        checked=tuple(checked_dirs),
                    ),
                    checked_dirs=tuple(checked_dirs),
                )
            return CudaRuntimeStatus(
                ready=True,
                source="external",
                runtime_dirs=group,
                missing_dlls=(),
                driver_available=True,
                message=f"已找到外部 GPU 运行库：{group[0]}",
                checked_dirs=tuple(checked_dirs),
            )
        if reason is not None:
            best_reason = reason
        if 0 < len(missing) < len(best_missing):
            best_missing = missing

    if not driver_available:
        source = "driver_missing"
    else:
        source = "missing"
    message = _build_missing_message(
        driver_available=driver_available,
        missing=best_missing,
        reason=best_reason,
        checked=tuple(checked_dirs),
    )
    return CudaRuntimeStatus(
        ready=False,
        source=source,
        missing_dlls=best_missing,
        driver_available=driver_available,
        message=message,
        checked_dirs=tuple(checked_dirs),
    )


def register_external_cuda_dirs(runtime_dirs: tuple[Path, ...]) -> None:
    """Register external runtime directories for the current process and children."""
    paths = [str(path) for path in runtime_dirs if path.is_dir()]
    if not paths:
        return
    if os.name == "nt":
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            for path in paths:
                _DLL_DIR_HANDLES.append(add_dll_directory(path))
    existing_path = os.environ.get("PATH", "")
    parts = [part for part in existing_path.split(os.pathsep) if part]
    for path in reversed(paths):
        if path not in parts:
            parts.insert(0, path)
    os.environ["PATH"] = os.pathsep.join(parts)
    # Pass the resolved runtime directories to ASR/alignment stage subprocesses.
    os.environ[RUNTIME_ENV_VAR] = os.pathsep.join(paths)


def configure_cuda_runtime(
    configured_dir: str | os.PathLike[str] | None = None,
    *,
    driver_check=None,
) -> CudaRuntimeStatus:
    """Detect the runtime and register external DLL directories when needed."""
    status = detect_cuda_runtime(configured_dir, driver_check=driver_check)
    if status.ready and status.source == "external":
        register_external_cuda_dirs(status.runtime_dirs)
    return status


__all__ = [
    "CudaRuntimeStatus",
    "MANIFEST_FILENAME",
    "REQUIRED_EXTERNAL_DLLS",
    "RUNTIME_DISPLAY_NAME",
    "RUNTIME_ENV_VAR",
    "RUNTIME_ID",
    "RUNTIME_PACK_FOLDER",
    "TORCH_BUILD",
    "candidate_runtime_groups",
    "configure_cuda_runtime",
    "default_local_runtime_dir",
    "detect_cuda_runtime",
    "is_nvidia_driver_available",
    "register_external_cuda_dirs",
    "torch_lib_dir",
]
