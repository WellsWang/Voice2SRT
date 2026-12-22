from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from voice2srt.align.mapping import is_alignment_kept_char
from voice2srt.align.validation import validate_alignment
from voice2srt.audio.vad import VadResult
from voice2srt.config import AppConfig
from voice2srt.core.errors import ProcessingCancelled
from voice2srt.core.models import AlignedUnit
from voice2srt.models.fakes import (
    FakeAlignerAdapter,
    FakeAsrAdapter,
    FakeInstaller,
    write_fake_component,
)
from voice2srt.models.manager import ModelManager
from voice2srt.workers.stage_runner import (
    AlignStageChunk,
    AlignStageOutput,
    AsrStageChunk,
    AsrStageOutput,
)
from tests.audio.helpers import vad_from_frame_flags
from tests.models.helpers import make_paths


class FakeVadAnalyzer:
    """Deterministic VAD analyzer for pipeline tests."""

    def __init__(
        self,
        *,
        result: VadResult | None = None,
        speech_intervals: Sequence[tuple[int, int]] | None = None,
        all_speech: bool = True,
        error: Exception | None = None,
        on_analyze: Callable[[threading.Event | None], None] | None = None,
    ) -> None:
        self.result = result
        self.speech_intervals = list(speech_intervals or [])
        self.all_speech = all_speech
        self.error = error
        self.on_analyze = on_analyze
        self.calls: list[int] = []

    def analyze(self, pcm, *, total_samples=None, cancel_event=None) -> VadResult:
        total = int(total_samples if total_samples is not None else len(pcm))
        self.calls.append(total)
        if self.on_analyze is not None:
            self.on_analyze(cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise ProcessingCancelled("已取消 VAD")
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        frame_count = (total + 511) // 512
        if self.speech_intervals:
            flags = []
            for frame in range(frame_count):
                start = frame * 512
                end = min(start + 512, total)
                midpoint = (start + end) / 2
                flags.append(
                    any(lo <= midpoint < hi for lo, hi in self.speech_intervals)
                )
            return vad_from_frame_flags(flags, total)
        flags = [self.all_speech] * frame_count
        return vad_from_frame_flags(flags, total)


def default_char_units(text: str, audio_length: int) -> list[AlignedUnit]:
    """Local units with one unit per alignable character, within audio length."""
    refs = [(index, ch) for index, ch in enumerate(text) if is_alignment_kept_char(ch)]
    if not refs:
        return []
    count = len(refs)
    units: list[AlignedUnit] = []
    for position, (char_index, ch) in enumerate(refs):
        start = (audio_length * position) // count
        end = (audio_length * (position + 1)) // count
        units.append(
            AlignedUnit(
                text=ch,
                char_start=char_index,
                char_end=char_index + 1,
                start_sample=start,
                end_sample=end,
            )
        )
    return units


class FakeStageRunner:
    """In-process fake for StageRunner backed by FakeAsrAdapter/FakeAlignerAdapter."""

    def __init__(
        self,
        *,
        asr_texts: str | Sequence[str] | Callable[[int, Mapping[str, Any]], str] = "你好世界！",
        language: str = "Chinese",
        unit_builder: Callable[[str, int], list[AlignedUnit]] | None = None,
        asr_error: Exception | None = None,
        align_error: Exception | None = None,
        on_asr: Callable[[Mapping[str, Any], threading.Event | None], None] | None = None,
        on_align: Callable[[Mapping[str, Any], threading.Event | None], None] | None = None,
        cancel_after_asr: bool = False,
        cancel_after_align: bool = False,
    ) -> None:
        self.asr_texts = asr_texts
        self.language = language
        self.unit_builder = unit_builder or default_char_units
        self.asr_error = asr_error
        self.align_error = align_error
        self.on_asr = on_asr
        self.on_align = on_align
        self.cancel_after_asr = cancel_after_asr
        self.cancel_after_align = cancel_after_align
        self.asr_requests: list[dict[str, Any]] = []
        self.align_requests: list[dict[str, Any]] = []
        self.asr_calls = 0
        self.align_calls = 0

    def _text_for(self, index: int, chunk: Mapping[str, Any]) -> str:
        if callable(self.asr_texts):
            return str(self.asr_texts(index, chunk))
        if isinstance(self.asr_texts, str):
            return self.asr_texts
        texts = list(self.asr_texts)
        if not texts:
            return ""
        return texts[index % len(texts)]

    @staticmethod
    def _read_pcm_slice(pcm_path: str, start: int, end: int) -> np.ndarray:
        path = Path(pcm_path)
        size = path.stat().st_size
        total = size // 4
        array = np.memmap(path, dtype="<f4", mode="r", shape=(total,))
        try:
            return np.array(array[start:end], dtype=np.float32, copy=True)
        finally:
            mm = getattr(array, "_mmap", None)
            if mm is not None:
                mm.close()

    @staticmethod
    def _notify(callback, status: Mapping[str, Any]) -> None:
        if callback is not None:
            callback(status)

    def run_asr(
        self,
        request: Mapping[str, Any],
        workspace: Path | str,
        *,
        cancel_event: Any = None,
        status_callback: Callable[[Mapping[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> AsrStageOutput:
        self.asr_calls += 1
        self.asr_requests.append(dict(request))
        chunks = list(request.get("chunks") or [])
        self._notify(
            status_callback,
            {"phase": "loading", "current": 0, "total": len(chunks), "message": "正在加载识别模型"},
        )
        if self.on_asr is not None:
            self.on_asr(request, cancel_event)
        if self.asr_error is not None:
            raise self.asr_error
        if cancel_event is not None and cancel_event.is_set():
            raise ProcessingCancelled("已取消识别")
        self._notify(
            status_callback,
            {"phase": "running", "current": 0, "total": len(chunks), "message": "正在识别分块"},
        )
        results: list[AsrStageChunk] = []
        pcm_path = str(request["pcm_path"])
        for position, chunk in enumerate(chunks, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ProcessingCancelled("已取消识别")
            start, end = int(chunk["start_sample"]), int(chunk["end_sample"])
            audio = self._read_pcm_slice(pcm_path, start, end)
            text = self._text_for(int(chunk["index"]), chunk)
            adapter = FakeAsrAdapter(text=text, language=self.language)
            raw = adapter.transcribe(audio, 16000)
            results.append(
                AsrStageChunk(
                    index=int(chunk["index"]),
                    text=raw.text,
                    language=raw.language,
                )
            )
            self._notify(
                status_callback,
                {
                    "phase": "running",
                    "current": position,
                    "total": len(chunks),
                    "message": f"已识别第 {position}/{len(chunks)} 块",
                },
            )
        self._notify(
            status_callback,
            {"phase": "done", "current": len(chunks), "total": len(chunks), "message": "识别完成"},
        )
        if self.cancel_after_asr and cancel_event is not None:
            cancel_event.set()
        return AsrStageOutput(
            chunks=tuple(results),
            metrics={"process": {"pid": 1001}, "load_s": 0.01, "infer_s": 0.02},
            raw={"stage": "asr"},
        )

    def run_align(
        self,
        request: Mapping[str, Any],
        workspace: Path | str,
        *,
        cancel_event: Any = None,
        status_callback: Callable[[Mapping[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> AlignStageOutput:
        self.align_calls += 1
        self.align_requests.append(dict(request))
        chunks = list(request.get("chunks") or [])
        self._notify(
            status_callback,
            {"phase": "loading", "current": 0, "total": len(chunks), "message": "正在加载对齐模型"},
        )
        if self.on_align is not None:
            self.on_align(request, cancel_event)
        if self.align_error is not None:
            raise self.align_error
        if cancel_event is not None and cancel_event.is_set():
            raise ProcessingCancelled("已取消对齐")
        self._notify(
            status_callback,
            {"phase": "running", "current": 0, "total": len(chunks), "message": "正在对齐分块"},
        )
        results: list[AlignStageChunk] = []
        pcm_path = str(request["pcm_path"])
        for position, chunk in enumerate(chunks, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise ProcessingCancelled("已取消对齐")
            start, end = int(chunk["start_sample"]), int(chunk["end_sample"])
            text = str(chunk.get("text") or "")
            language = str(chunk.get("language") or "")
            audio = self._read_pcm_slice(pcm_path, start, end)
            if not text.strip():
                units: list[AlignedUnit] = []
            else:
                local_units = self.unit_builder(text, len(audio))
                validate_alignment(local_units, text, len(audio), chunk_index=int(chunk["index"]))
                adapter = FakeAlignerAdapter(units=local_units)
                aligned = adapter.align(audio, text, language)
                units = [
                    AlignedUnit(
                        text=unit.text,
                        char_start=unit.char_start,
                        char_end=unit.char_end,
                        start_sample=start + unit.start_sample,
                        end_sample=start + unit.end_sample,
                        confidence=unit.confidence,
                    )
                    for unit in aligned
                ]
            results.append(
                AlignStageChunk(
                    index=int(chunk["index"]),
                    language_used=language or "Chinese",
                    units=tuple(units),
                    mode="direct",
                    attempts=1,
                )
            )
            self._notify(
                status_callback,
                {
                    "phase": "running",
                    "current": position,
                    "total": len(chunks),
                    "message": f"已对齐第 {position}/{len(chunks)} 块",
                },
            )
        self._notify(
            status_callback,
            {"phase": "done", "current": len(chunks), "total": len(chunks), "message": "对齐完成"},
        )
        if self.cancel_after_align and cancel_event is not None:
            cancel_event.set()
        return AlignStageOutput(
            chunks=tuple(results),
            metrics={"process": {"pid": 1002}, "load_s": 0.01, "infer_s": 0.03},
            raw={"stage": "align"},
        )


def make_pipeline_env(tmp_path: Path, *, with_local_models: bool = True):
    """Isolated ModelManager (fake local 0.6B + aligner) and AppConfig."""
    paths = make_paths(tmp_path)
    manager = ModelManager(paths, installer=FakeInstaller(models_root=paths.models_dir))
    if with_local_models:
        write_fake_component(manager.models_root, manager.snapshot.components["qwen3-asr-0.6b"])
        write_fake_component(
            manager.models_root, manager.snapshot.components["qwen3-forced-aligner-0.6b"]
        )
        manager.refresh_local()
        manager.select_model("qwen3-asr-0.6b")
    config = AppConfig(paths=paths)
    return paths, manager, config
