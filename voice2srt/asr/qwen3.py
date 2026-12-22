"""Qwen3-ASR local Transformers adapter (offline, local model directory).

The heavy ``qwen_asr`` / ``torch`` imports happen only inside :meth:`load`.
Offline environment variables are forced before those imports so the library
never attempts to contact Hugging Face / ModelScope during inference.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from voice2srt.config import SAMPLE_RATE
from voice2srt.core.errors import ModelLoadError, Voice2SRTError
from voice2srt.core.models import RawTranscript
from voice2srt.inference_runtime import (
    apply_offline_environment,
    dtype_name,
    release_model,
    reset_peak_memory,
    resolve_device_and_dtype,
    synchronize,
    translate_inference_exception,
)

AsrModelLoader = Callable[[Path, str, Any, int], Any]


def _default_model_loader(model_dir: Path, device: str, dtype: Any, max_new_tokens: int) -> Any:
    from qwen_asr import Qwen3ASRModel

    return Qwen3ASRModel.from_pretrained(
        str(model_dir),
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=1,
        max_new_tokens=max_new_tokens,
    )


def _force_deterministic(wrapper: Any) -> None:
    """Ensure greedy decoding even if a model generation config enables sampling."""
    candidates = [getattr(wrapper, "model", None), wrapper]
    for obj in candidates:
        if obj is None:
            continue
        generation_config = getattr(obj, "generation_config", None)
        if generation_config is not None:
            if isinstance(generation_config, dict):
                generation_config["do_sample"] = False
            else:
                try:
                    setattr(generation_config, "do_sample", False)
                except (AttributeError, TypeError):
                    pass
        if hasattr(obj, "eval") and callable(obj.eval):
            try:
                obj.eval()
            except Exception:  # noqa: BLE001 - best effort only
                pass


def _result_fields(result: Any) -> tuple[str, str]:
    if isinstance(result, dict):
        text = result.get("text", "")
        language = result.get("language", "")
    else:
        text = getattr(result, "text", "")
        language = getattr(result, "language", "")
    return str(text or "").strip(), str(language or "").strip()


class Qwen3AsrAdapter:
    """Local Qwen3-ASR engine implementing the frozen :class:`AsrEngine` protocol."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        device: str | None = None,
        dtype: str | Any | None = None,
        max_new_tokens: int = 512,
        model_loader: AsrModelLoader | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._device_arg = device
        self._dtype_arg = dtype
        self.max_new_tokens = int(max_new_tokens)
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self._model_loader: AsrModelLoader = model_loader or _default_model_loader
        self._model: Any | None = None
        self.device: str | None = None
        self.dtype: Any | None = None
        self.load_time_s: float | None = None
        self.offline_environment = apply_offline_environment()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def name(self) -> str:
        return f"qwen3_asr:{self.model_dir.name}"

    def load(self) -> "Qwen3AsrAdapter":
        if self._model is not None:
            return self
        if not self.model_dir.is_dir():
            raise ModelLoadError(f"ASR 模型目录不存在或不是目录：{self.model_dir}")
        apply_offline_environment()
        model_label = self.model_dir.name
        try:
            device, resolved_dtype = resolve_device_and_dtype(self._device_arg, self._dtype_arg)
        except Voice2SRTError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(
                exc, action="加载识别模型", model_label=model_label
            ) from exc
        reset_peak_memory(device)
        started = time.perf_counter()
        try:
            wrapper = self._model_loader(self.model_dir.resolve(), device, resolved_dtype, self.max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(
                exc, action="加载识别模型", model_label=model_label
            ) from exc
        synchronize(device)
        self.load_time_s = time.perf_counter() - started
        _force_deterministic(wrapper)
        self._model = wrapper
        self.device = device
        self.dtype = resolved_dtype
        return self

    def unload(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            release_model(model)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> RawTranscript:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Qwen3-ASR 需要 {SAMPLE_RATE} Hz 音频，收到 {sample_rate}")
        array = np.asarray(audio, dtype=np.float32)
        if array.ndim != 1:
            raise ValueError("audio 必须是一维 float32 PCM")
        if array.size == 0:
            return RawTranscript(text="", language="")
        self.load()
        assert self._model is not None
        try:
            results = self._model.transcribe(
                audio=(array, sample_rate),
                language=None,
                return_time_stamps=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(
                exc, action="语音识别", model_label=self.model_dir.name
            ) from exc
        if not results:
            return RawTranscript(text="", language="")
        text, language = _result_fields(results[0])
        return RawTranscript(text=text, language=language)

    def metrics(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "dtype": dtype_name(self.dtype) if self.dtype is not None else None,
            "load_s": round(self.load_time_s, 3) if self.load_time_s is not None else None,
        }


__all__ = ["Qwen3AsrAdapter"]
