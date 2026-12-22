"""Shared runtime helpers for local inference adapters and stage subprocesses.

Keeps offline environment setup, device/dtype selection, CUDA memory metrics
and readable error translation in one place. Heavy imports (torch) happen
lazily so importing this module stays cheap for tests and UI code.
"""

from __future__ import annotations

import gc
import os
from collections.abc import MutableMapping
from typing import Any

from voice2srt.core.errors import (
    ModelInferenceError,
    ModelLoadError,
    ModelOutOfMemoryError,
    ProcessingCancelled,
    Voice2SRTError,
)

OFFLINE_ENVIRONMENT: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
}

OOM_HINT = (
    "请改用更轻量的本地模型（例如 Qwen3-ASR-0.6B），"
    "或在没有足够独立显存时使用 CPU 模式后重试。"
)

_OOM_MARKERS = (
    "out of memory",
    "cuda out of memory",
    "cuda oom",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "not enough memory",
    "insufficient memory",
    "显存不足",
    "内存不足",
    "outofmemoryerror",
)


def apply_offline_environment(
    env: MutableMapping[str, str] | None = None,
    *,
    force: bool = True,
) -> dict[str, str]:
    """Force offline Hugging Face/Transformers behavior before model imports.

    Returns the mapping that was applied. ``force=False`` only fills variables
    that are unset (useful for tests inspecting overrides).
    """
    target = os.environ if env is None else env
    for key, value in OFFLINE_ENVIRONMENT.items():
        if force or key not in target:
            target[key] = value
    return dict(OFFLINE_ENVIRONMENT)


def _import_torch():
    import torch

    return torch


def device_type(device: str | None) -> str:
    if not device:
        return "cpu"
    return "cuda" if str(device).lower().startswith("cuda") else "cpu"


def resolve_device_and_dtype(
    device: str | None = None,
    dtype: str | None = None,
) -> tuple[str, Any]:
    """Resolve default device/dtype: CUDA + bfloat16 when available, else CPU + float32."""
    torch = _import_torch()
    if device is None or not str(device).strip():
        resolved_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = str(device).strip()
    if dtype is None or not str(dtype).strip():
        resolved_dtype = torch.bfloat16 if device_type(resolved_device) == "cuda" else torch.float32
    elif isinstance(dtype, str):
        name = dtype.strip()
        if name.startswith("torch."):
            name = name[len("torch.") :]
        resolved_dtype = getattr(torch, name, None)
        if resolved_dtype is None:
            raise ValueError(f"不支持的 dtype：{dtype!r}")
    else:
        resolved_dtype = dtype
    return resolved_device, resolved_dtype


def dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def reset_peak_memory(device: str | None) -> None:
    if device_type(device) != "cuda":
        return
    try:
        torch = _import_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 - metrics must never break inference
        pass


def synchronize(device: str | None) -> None:
    if device_type(device) != "cuda":
        return
    try:
        torch = _import_torch()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def collect_vram_metrics(device: str | None) -> dict[str, float]:
    """Collect CUDA peak/remaining memory in MB; returns {} for CPU/unavailable."""
    if device_type(device) != "cuda":
        return {}
    try:
        torch = _import_torch()
        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info()
        allocated = float(torch.cuda.max_memory_allocated()) / 1024**2
        reserved = float(torch.cuda.max_memory_reserved()) / 1024**2
        return {
            "max_memory_allocated_mb": round(allocated, 1),
            "max_memory_reserved_mb": round(reserved, 1),
            "peak_vram_mb": round(allocated, 1),
            "free_vram_mb_after": round(free / 1024**2, 1),
            "total_vram_mb": round(total / 1024**2, 1),
        }
    except Exception:  # noqa: BLE001
        return {}


def release_model(model: Any) -> None:
    """Best-effort release for adapters; stage subprocess exit still does the real cleanup."""
    try:
        del model
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    try:
        torch = _import_torch()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def is_oom_error(exc: BaseException | str) -> bool:
    if isinstance(exc, ModelOutOfMemoryError):
        return True
    if isinstance(exc, str):
        text = exc.lower()
    else:
        text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _OOM_MARKERS)


def oom_message(action: str, model_label: str | None = None) -> str:
    target = f"（{model_label}）" if model_label else ""
    return f"显存不足：{action}失败{target}。{OOM_HINT}"


def translate_inference_exception(
    exc: BaseException,
    *,
    action: str,
    model_label: str | None = None,
) -> Voice2SRTError:
    """Convert arbitrary adapter/model exceptions into readable core errors."""
    if isinstance(exc, (ProcessingCancelled, ModelLoadError, ModelInferenceError)):
        return exc
    if is_oom_error(exc):
        return ModelOutOfMemoryError(oom_message(action, model_label))
    return ModelInferenceError(f"{action}失败：{exc}")


__all__ = [
    "OFFLINE_ENVIRONMENT",
    "OOM_HINT",
    "apply_offline_environment",
    "collect_vram_metrics",
    "device_type",
    "dtype_name",
    "is_oom_error",
    "oom_message",
    "release_model",
    "reset_peak_memory",
    "resolve_device_and_dtype",
    "synchronize",
    "translate_inference_exception",
]
