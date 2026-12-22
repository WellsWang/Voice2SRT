from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


class FakeInnerModel:
    def __init__(self) -> None:
        self.generation_config = SimpleNamespace(do_sample=True, temperature=0.7)
        self.eval_called = False

    def eval(self) -> "FakeInnerModel":
        self.eval_called = True
        return self


class FakeAsrWrapper:
    """Fake qwen_asr.Qwen3ASRModel wrapper for adapter/stage tests."""

    def __init__(
        self,
        results: list[tuple[str, str]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = list(results or [])
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.model = FakeInnerModel()

    def transcribe(self, *, audio, language=None, return_time_stamps=False):
        array, sample_rate = audio
        self.calls.append(
            {
                "samples": len(array),
                "sample_rate": sample_rate,
                "language": language,
                "return_time_stamps": return_time_stamps,
                "first_value": float(array[0]) if len(array) else None,
            }
        )
        if self.error is not None:
            raise self.error
        if self.results:
            text, lang = self.results.pop(0)
        else:
            text, lang = "", ""
        return [SimpleNamespace(text=text, language=lang)]


class FakeAsrLoader:
    def __init__(self, wrapper: FakeAsrWrapper | None = None) -> None:
        self.wrapper = wrapper or FakeAsrWrapper()
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def __call__(self, model_dir, device, dtype, max_new_tokens):
        self.calls.append(
            {
                "model_dir": Path(model_dir),
                "device": device,
                "dtype": dtype,
                "max_new_tokens": max_new_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        return self.wrapper


class FakeAlignItem:
    def __init__(self, text: str, start_time: float, end_time: float, confidence: float | None = None) -> None:
        self.text = text
        self.start_time = start_time
        self.end_time = end_time
        if confidence is not None:
            self.confidence = confidence


class FakeAlignResult:
    def __init__(self, items: list[FakeAlignItem]) -> None:
        self.items = list(items)

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


class FakeAlignerWrapper:
    """Fake qwen_asr.Qwen3ForcedAligner wrapper."""

    def __init__(self, handler=None, *, error: Exception | None = None) -> None:
        self.handler = handler
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.model = FakeInnerModel()

    def align(self, *, audio, text, language):
        array, sample_rate = audio
        self.calls.append(
            {
                "samples": len(array),
                "sample_rate": sample_rate,
                "text": text,
                "language": language,
            }
        )
        if self.error is not None:
            raise self.error
        if self.handler is not None:
            items = self.handler(array, text, language, len(self.calls))
        else:
            items = []
        if items and isinstance(items[0], (list,)) and items[0] and isinstance(items[0][0], FakeAlignItem):
            return [FakeAlignResult(group) for group in items]
        return [FakeAlignResult(list(items))]


class FakeAlignerLoader:
    def __init__(self, wrapper: FakeAlignerWrapper | None = None) -> None:
        self.wrapper = wrapper or FakeAlignerWrapper()
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def __call__(self, model_dir, device, dtype, *args):
        self.calls.append({"model_dir": Path(model_dir), "device": device, "dtype": dtype})
        if self.error is not None:
            raise self.error
        return self.wrapper


class FakeEngine:
    """Minimal engine for execute_*_stage tests."""

    def __init__(self, *, texts=None, error: Exception | None = None, load_error: Exception | None = None) -> None:
        self.texts = list(texts or [])
        self.error = error
        self.load_error = load_error
        self.load_calls = 0
        self.audio_calls: list[np.ndarray] = []
        self.device = "cpu"
        self.dtype = None

    def load(self):
        self.load_calls += 1
        if self.load_error is not None:
            raise self.load_error
        return self

    def transcribe(self, audio, sample_rate):
        self.audio_calls.append(np.array(audio, copy=True))
        if self.error is not None:
            raise self.error
        if self.texts:
            item = self.texts.pop(0)
            if isinstance(item, tuple):
                text, language = item
            else:
                text, language = item, "Chinese"
        else:
            text, language = "", ""
        return SimpleNamespace(text=text, language=language)


def write_f32_pcm(path: Path, samples: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(samples, dtype="<f4")
    path.write_bytes(array.tobytes())
    return path
