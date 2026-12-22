"""Alignment validation recovery (design 8.2).

Recovery order for one chunk:
1. Validate the whole-chunk alignment result.
2. On failure, split the chunk by VAD speech segments using the initial
   attempt's character mapping to assign transcript spans, re-align each
   segment, then validate the concatenated result.
3. If that still fails, split text into native-punctuation sentences, slice
   audio around each sentence's approximate initial time range, re-align each
   sentence, then validate the concatenated result.
4. Otherwise raise :class:`AlignmentError` naming the chunk. Timestamps are
   never invented by averaging text across time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from voice2srt.align.mapping import (
    has_alignable_text,
    split_sentences_with_spans,
)
from voice2srt.align.validation import validate_alignment
from voice2srt.core.errors import AlignmentError, ModelLoadError, ProcessingCancelled
from voice2srt.core.models import AlignedUnit
from voice2srt.inference_runtime import is_oom_error, translate_inference_exception


@dataclass(frozen=True)
class AlignmentOutcome:
    """Accepted alignment units for one chunk (chunk-local samples)."""

    units: tuple[AlignedUnit, ...]
    mode: str  # "direct" | "vad_split" | "sentence_split" | "empty"
    attempts: int
    failed_attempts: tuple[str, ...] = ()


def _offset_units(
    units: Sequence[AlignedUnit],
    *,
    sample_offset: int,
    char_offset: int,
) -> list[AlignedUnit]:
    return [
        AlignedUnit(
            text=unit.text,
            char_start=unit.char_start + char_offset,
            char_end=unit.char_end + char_offset,
            start_sample=unit.start_sample + sample_offset,
            end_sample=unit.end_sample + sample_offset,
            confidence=unit.confidence,
        )
        for unit in units
    ]


def _usable_for_splitting(units: Sequence[AlignedUnit], text_length: int) -> bool:
    if not units:
        return False
    previous_char = -1
    for unit in units:
        if unit.char_start < 0 or unit.char_end <= unit.char_start or unit.char_end > text_length:
            return False
        if unit.char_start < previous_char:
            return False
        previous_char = unit.char_end
    return True


def _clamp_int(value: int, low: int, high: int) -> int:
    return int(min(high, max(low, value)))


def _normalize_segments(
    vad_segments: Sequence[tuple[int, int]] | None,
    length: int,
) -> list[tuple[int, int]]:
    if not vad_segments:
        return []
    result: list[tuple[int, int]] = []
    for raw_start, raw_end in vad_segments:
        start = _clamp_int(int(raw_start), 0, length)
        end = _clamp_int(int(raw_end), 0, length)
        if end > start:
            result.append((start, end))
    result.sort()
    return result


def _align_and_validate(
    aligner: object,
    audio: np.ndarray,
    text: str,
    language: str,
    *,
    chunk_index: int,
) -> list[AlignedUnit]:
    units = list(aligner.align(audio, text, language))  # type: ignore[attr-defined]
    validate_alignment(units, text, len(audio), chunk_index=chunk_index)
    return units


def _try_vad_split(
    aligner: object,
    audio: np.ndarray,
    text: str,
    language: str,
    initial_units: Sequence[AlignedUnit],
    segments: list[tuple[int, int]],
    *,
    chunk_index: int,
) -> list[AlignedUnit]:
    if len(segments) < 2 and segments == [(0, len(audio))]:
        raise AlignmentError("VAD 仅给出一个覆盖全部分块的语音段，无法按语音段拆小")
    groups: list[list[AlignedUnit]] = [[] for _ in segments]
    for unit in initial_units:
        midpoint = (unit.start_sample + unit.end_sample) // 2
        assigned = None
        for seg_index, (seg_start, seg_end) in enumerate(segments):
            if seg_start <= midpoint < seg_end:
                assigned = seg_index
                break
        if assigned is None:
            assigned = min(
                range(len(segments)),
                key=lambda idx: min(
                    abs(midpoint - segments[idx][0]),
                    abs(midpoint - segments[idx][1]),
                ),
            )
        groups[assigned].append(unit)

    combined: list[AlignedUnit] = []
    for (seg_start, seg_end), group_units in zip(segments, groups):
        if not group_units:
            continue
        char_start = min(unit.char_start for unit in group_units)
        char_end = max(unit.char_end for unit in group_units)
        if char_end <= char_start:
            raise AlignmentError("VAD 分段无法映射到有效的原始文本区间")
        sub_text = text[char_start:char_end]
        if not has_alignable_text(sub_text):
            continue
        sub_audio = np.ascontiguousarray(audio[seg_start:seg_end], dtype=np.float32)
        if sub_audio.size == 0:
            raise AlignmentError("VAD 语音段音频为空")
        sub_units = _align_and_validate(
            aligner,
            sub_audio,
            sub_text,
            language,
            chunk_index=chunk_index,
        )
        combined.extend(_offset_units(sub_units, sample_offset=seg_start, char_offset=char_start))
    if not combined:
        raise AlignmentError("VAD 分段重对齐没有得到任何单元")
    validate_alignment(combined, text, len(audio), chunk_index=chunk_index)
    return combined


def _try_sentence_split(
    aligner: object,
    audio: np.ndarray,
    text: str,
    language: str,
    initial_units: Sequence[AlignedUnit],
    *,
    chunk_index: int,
) -> list[AlignedUnit]:
    spans = split_sentences_with_spans(text)
    if len(spans) < 2:
        raise AlignmentError("文本没有多个原生句子，无法按句拆小")
    groups: list[list[AlignedUnit]] = [[] for _ in spans]
    last_assigned = 0
    for unit in initial_units:
        midpoint_char = (unit.char_start + unit.char_end) // 2
        midpoint_char = _clamp_int(midpoint_char, 0, max(0, len(text) - 1))
        assigned = None
        for index, (span_start, span_end) in enumerate(spans):
            if span_start <= midpoint_char < span_end:
                assigned = index
                break
        if assigned is None:
            # Unit lies in inter-sentence punctuation; keep sequence order.
            assigned = min(
                last_assigned,
                len(spans) - 1,
            )
        groups[assigned].append(unit)
        last_assigned = assigned
    if any(not group for group in groups):
        raise AlignmentError("部分句子没有可用的初始对齐单元，无法按句拆小")

    length = len(audio)
    approximate: list[tuple[int, int]] = []
    for group in groups:
        start = _clamp_int(min(unit.start_sample for unit in group), 0, length)
        end = _clamp_int(max(unit.end_sample for unit in group), 0, length)
        approximate.append((start, max(start, end)))

    boundaries = [0] * (len(groups) + 1)
    boundaries[-1] = length
    for index in range(1, len(groups)):
        previous_end = approximate[index - 1][1]
        next_start = approximate[index][0]
        if next_start >= previous_end:
            boundary = (previous_end + next_start) // 2
        else:
            boundary = previous_end
        boundary = _clamp_int(boundary, boundaries[index - 1], length)
        boundaries[index] = boundary

    combined: list[AlignedUnit] = []
    for index, ((span_start, span_end), group_units) in enumerate(zip(spans, groups)):
        slice_start = boundaries[index]
        slice_end = boundaries[index + 1]
        if slice_end <= slice_start:
            raise AlignmentError("按句拆小得到了空的音频片段")
        sub_audio = np.ascontiguousarray(audio[slice_start:slice_end], dtype=np.float32)
        sub_text = text[span_start:span_end]
        sub_units = _align_and_validate(
            aligner,
            sub_audio,
            sub_text,
            language,
            chunk_index=chunk_index,
        )
        combined.extend(
            _offset_units(sub_units, sample_offset=slice_start, char_offset=span_start)
        )
    validate_alignment(combined, text, length, chunk_index=chunk_index)
    return combined


def align_with_recovery(
    aligner: object,
    audio: np.ndarray,
    text: str,
    language: str,
    *,
    vad_segments: Sequence[tuple[int, int]] | None = None,
    chunk_index: int = 0,
) -> AlignmentOutcome:
    """Align one chunk with validation and split-and-retry recovery."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError("audio 必须是一维 PCM 数组")
    length = len(array)
    if not has_alignable_text(text):
        return AlignmentOutcome(units=(), mode="empty", attempts=0)
    if length <= 0:
        raise AlignmentError(f"分块 {chunk_index} 对齐失败：分块音频为空")

    failures: list[str] = []
    initial_units: list[AlignedUnit] | None = None
    try:
        candidate = list(aligner.align(array, text, language))  # type: ignore[attr-defined]
        initial_units = candidate
        validate_alignment(candidate, text, length, chunk_index=chunk_index)
        return AlignmentOutcome(units=tuple(candidate), mode="direct", attempts=1)
    except (ModelLoadError, ProcessingCancelled):
        raise
    except Exception as exc:  # noqa: BLE001 - validation/recovery boundary
        if is_oom_error(exc):
            raise translate_inference_exception(exc, action="强制对齐") from exc
        failures.append(f"整体对齐：{exc}")

    attempts = 1
    if initial_units is not None and _usable_for_splitting(initial_units, len(text)):
        segments = _normalize_segments(vad_segments, length)
        if len(segments) >= 2:
            attempts += 1
            try:
                recovered = _try_vad_split(
                    aligner,
                    array,
                    text,
                    language,
                    initial_units,
                    segments,
                    chunk_index=chunk_index,
                )
                return AlignmentOutcome(
                    units=tuple(recovered),
                    mode="vad_split",
                    attempts=attempts,
                    failed_attempts=tuple(failures),
                )
            except (ModelLoadError, ProcessingCancelled):
                raise
            except Exception as exc:  # noqa: BLE001
                if is_oom_error(exc):
                    raise translate_inference_exception(exc, action="强制对齐") from exc
                failures.append(f"按 VAD 语音段拆小：{exc}")

        spans = split_sentences_with_spans(text)
        if len(spans) >= 2:
            attempts += 1
            try:
                recovered = _try_sentence_split(
                    aligner,
                    array,
                    text,
                    language,
                    initial_units,
                    chunk_index=chunk_index,
                )
                return AlignmentOutcome(
                    units=tuple(recovered),
                    mode="sentence_split",
                    attempts=attempts,
                    failed_attempts=tuple(failures),
                )
            except (ModelLoadError, ProcessingCancelled):
                raise
            except Exception as exc:  # noqa: BLE001
                if is_oom_error(exc):
                    raise translate_inference_exception(exc, action="强制对齐") from exc
                failures.append(f"按句拆小：{exc}")

    last_failure = failures[-1] if failures else "未知对齐失败"
    raise AlignmentError(
        f"分块 {chunk_index} 对齐失败（已尝试 {attempts} 次）：{last_failure}"
    )


__all__ = ["AlignmentOutcome", "align_with_recovery"]
