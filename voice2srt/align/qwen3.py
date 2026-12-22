"""Qwen3-ForcedAligner local adapter (offline, local model directory).

Converts aligner seconds to chunk-local 16 kHz sample indices and maps aligned
tokens back to original transcript character ranges. Global offsets and final
validation/recovery are applied by the align stage / pipeline.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from voice2srt.align.mapping import (
    choose_alignment_language,
    has_alignable_text,
    map_tokens_to_char_ranges,
)
from voice2srt.config import SAMPLE_RATE
from voice2srt.core.errors import AlignmentError, ModelLoadError, Voice2SRTError
from voice2srt.core.models import AlignedUnit
from voice2srt.inference_runtime import (
    apply_offline_environment,
    dtype_name,
    release_model,
    reset_peak_memory,
    resolve_device_and_dtype,
    synchronize,
    translate_inference_exception,
)

AlignerModelLoader = Callable[[Path, str, Any], Any]


def _default_model_loader(model_dir: Path, device: str, dtype: Any) -> Any:
    from qwen_asr import Qwen3ForcedAligner

    return Qwen3ForcedAligner.from_pretrained(
        str(model_dir),
        dtype=dtype,
        device_map=device,
    )


def seconds_to_samples(seconds: float) -> int:
    """Round aligner seconds to 16 kHz samples (half up for non-negative values)."""
    value = float(seconds)
    if not math.isfinite(value):
        raise AlignmentError(f"对齐时间不是有限数字：{seconds!r}")
    scaled = value * SAMPLE_RATE
    if scaled >= 0:
        return int(math.floor(scaled + 0.5))
    return -int(math.floor(-scaled + 0.5))


def _extract_items(result: Any) -> list[Any]:
    if result is None:
        return []
    items = getattr(result, "items", None)
    if items is not None:
        return list(items)
    if isinstance(result, (list, tuple)):
        return list(result)
    try:
        return list(result)
    except TypeError:
        return []


def _item_confidence(item: Any) -> float | None:
    value = getattr(item, "confidence", None)
    if value is None:
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    return confidence if math.isfinite(confidence) else None


class Qwen3ForcedAlignerAdapter:
    """Local Qwen3-ForcedAligner implementing the frozen :class:`ForcedAligner` protocol."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        device: str | None = None,
        dtype: str | Any | None = None,
        model_loader: AlignerModelLoader | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._device_arg = device
        self._dtype_arg = dtype
        self._model_loader: AlignerModelLoader = model_loader or _default_model_loader
        self._model: Any | None = None
        self.device: str | None = None
        self.dtype: Any | None = None
        self.load_time_s: float | None = None
        self.offline_environment = apply_offline_environment()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def name(self) -> str:
        return f"qwen3_forced_aligner:{self.model_dir.name}"

    def load(self) -> "Qwen3ForcedAlignerAdapter":
        if self._model is not None:
            return self
        if not self.model_dir.is_dir():
            raise ModelLoadError(f"对齐模型目录不存在或不是目录：{self.model_dir}")
        apply_offline_environment()
        model_label = self.model_dir.name
        try:
            device, resolved_dtype = resolve_device_and_dtype(self._device_arg, self._dtype_arg)
        except Voice2SRTError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(
                exc, action="加载对齐模型", model_label=model_label
            ) from exc
        reset_peak_memory(device)
        started = time.perf_counter()
        try:
            wrapper = self._model_loader(self.model_dir.resolve(), device, resolved_dtype)
            inner = getattr(wrapper, "model", None)
            if inner is not None and hasattr(inner, "eval") and callable(inner.eval):
                inner.eval()
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(
                exc, action="加载对齐模型", model_label=model_label
            ) from exc
        synchronize(device)
        self.load_time_s = time.perf_counter() - started
        self._model = wrapper
        self.device = device
        self.dtype = resolved_dtype
        return self

    def unload(self) -> None:
        model = self._model
        self._model = None
        if model is not None:
            release_model(model)

    def align(self, audio: np.ndarray, text: str, language: str) -> list[AlignedUnit]:
        array = np.asarray(audio, dtype=np.float32)
        if array.ndim != 1:
            raise ValueError("audio 必须是一维 float32 PCM")
        if not has_alignable_text(text):
            return []
        if array.size == 0:
            raise AlignmentError("分块音频为空，无法强制对齐")
        self.load()
        assert self._model is not None
        align_language = choose_alignment_language(text, language)
        try:
            results = self._model.align(
                audio=(array, SAMPLE_RATE),
                text=text,
                language=align_language,
            )
        except Voice2SRTError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(
                exc, action="强制对齐", model_label=self.model_dir.name
            ) from exc
        if not results:
            return []
        items = _extract_items(results[0])
        if not items:
            return []
        token_texts = [str(getattr(item, "text", "")) for item in items]
        ranges = map_tokens_to_char_ranges(text, token_texts)
        units: list[AlignedUnit] = []
        for index, (item, token_text, (char_start, char_end)) in enumerate(
            zip(items, token_texts, ranges)
        ):
            start_seconds = getattr(item, "start_time", None)
            end_seconds = getattr(item, "end_time", None)
            if start_seconds is None or end_seconds is None:
                raise AlignmentError(f"对齐器返回的第 {index} 个单元缺少起止时间")
            try:
                start_sample = seconds_to_samples(start_seconds)
                end_sample = seconds_to_samples(end_seconds)
            except (TypeError, ValueError) as exc:
                raise AlignmentError(f"对齐器返回的第 {index} 个单元时间无效：{exc}") from exc
            if start_sample < 0 or end_sample < start_sample:
                raise AlignmentError(
                    f"对齐器返回的第 {index} 个单元时间范围无效：{start_seconds!r}→{end_seconds!r}"
                )
            clean_text = str(token_text).strip()
            if not clean_text:
                raise AlignmentError(f"对齐器返回的第 {index} 个单元文本为空")
            units.append(
                AlignedUnit(
                    text=clean_text,
                    char_start=char_start,
                    char_end=char_end,
                    start_sample=start_sample,
                    end_sample=end_sample,
                    confidence=_item_confidence(item),
                )
            )
        return units

    def metrics(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "dtype": dtype_name(self.dtype) if self.dtype is not None else None,
            "load_s": round(self.load_time_s, 3) if self.load_time_s is not None else None,
        }


__all__ = ["Qwen3ForcedAlignerAdapter", "seconds_to_samples"]
