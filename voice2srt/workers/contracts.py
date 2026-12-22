"""JSON request contracts shared by the main process and stage subprocesses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice2srt.config import SAMPLE_RATE

STAGE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class AsrChunkInput:
    index: int
    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        for name in ("index", "start_sample", "end_sample"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"AsrChunkInput.{name} 必须是整数")
        if self.index < 0:
            raise ValueError("AsrChunkInput.index 不能为负")
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise ValueError("AsrChunkInput 分块采样范围无效")

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
        }


@dataclass(frozen=True)
class AlignChunkInput:
    index: int
    start_sample: int
    end_sample: int
    text: str
    language: str = ""
    vad_segments: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        for name in ("index", "start_sample", "end_sample"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"AlignChunkInput.{name} 必须是整数")
        if self.index < 0:
            raise ValueError("AlignChunkInput.index 不能为负")
        if self.start_sample < 0 or self.end_sample <= self.start_sample:
            raise ValueError("AlignChunkInput 分块采样范围无效")
        if not isinstance(self.text, str):
            raise TypeError("AlignChunkInput.text 必须是字符串")
        if not isinstance(self.language, str):
            raise TypeError("AlignChunkInput.language 必须是字符串")
        segments: list[tuple[int, int]] = []
        for segment in self.vad_segments:
            if len(segment) != 2:
                raise ValueError("AlignChunkInput.vad_segments 的每项必须是 (start, end)")
            start, end = segment
            if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
                raise TypeError("AlignChunkInput.vad_segments 采样点必须是整数")
            length = self.end_sample - self.start_sample
            if start < 0 or end > length or end <= start:
                raise ValueError("AlignChunkInput.vad_segments 必须是分块内的有效局部采样区间")
            segments.append((start, end))
        object.__setattr__(self, "vad_segments", tuple(segments))

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_sample": self.start_sample,
            "end_sample": self.end_sample,
            "text": self.text,
            "language": self.language,
            "vad_segments": [[start, end] for start, end in self.vad_segments],
        }


def _component_dict(component_id: str, adapter: str, model_dir: Path | str) -> dict[str, Any]:
    if not isinstance(component_id, str) or not component_id.strip():
        raise ValueError("component_id 不能为空")
    if not isinstance(adapter, str) or not adapter.strip():
        raise ValueError("adapter 不能为空")
    return {
        "id": component_id,
        "adapter": adapter,
        "model_dir": str(Path(model_dir).resolve()),
    }


def make_asr_request(
    pcm_path: Path | str,
    *,
    component_id: str,
    adapter: str,
    model_dir: Path | str,
    chunks: Iterable[AsrChunkInput],
    device: str | None = None,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    chunk_items = list(chunks)
    if not chunk_items:
        raise ValueError("ASR 请求至少需要一个分块")
    return {
        "schema_version": STAGE_SCHEMA_VERSION,
        "stage": "asr",
        "pcm_path": str(Path(pcm_path).resolve()),
        "sample_rate": SAMPLE_RATE,
        "component": _component_dict(component_id, adapter, model_dir),
        "options": {"device": device, "max_new_tokens": int(max_new_tokens)},
        "chunks": [chunk.to_dict() for chunk in chunk_items],
    }


def make_align_request(
    pcm_path: Path | str,
    *,
    component_id: str,
    adapter: str,
    model_dir: Path | str,
    chunks: Iterable[AlignChunkInput],
    device: str | None = None,
) -> dict[str, Any]:
    chunk_items = list(chunks)
    if not chunk_items:
        raise ValueError("对齐请求至少需要一个分块")
    return {
        "schema_version": STAGE_SCHEMA_VERSION,
        "stage": "align",
        "pcm_path": str(Path(pcm_path).resolve()),
        "sample_rate": SAMPLE_RATE,
        "component": _component_dict(component_id, adapter, model_dir),
        "options": {"device": device},
        "chunks": [chunk.to_dict() for chunk in chunk_items],
    }


__all__ = [
    "STAGE_SCHEMA_VERSION",
    "AlignChunkInput",
    "AsrChunkInput",
    "make_align_request",
    "make_asr_request",
]
