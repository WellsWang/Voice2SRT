"""Pause classification from alignment gaps + VAD silence ratio (design 7.3, 9.3)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from voice2srt.audio.vad import VadResult
from voice2srt.config import SAMPLE_RATE, PauseConfig
from voice2srt.core.models import AlignedUnit
from voice2srt.text.tokens import ProtectedSpan, find_protected_spans, is_boundary_protected

logger = logging.getLogger(__name__)

VAD_UNAVAILABLE_WARNING = "VAD 不可用，按时间间隙断句"


class PauseCategory(StrEnum):
    SENTENCE = "sentence"
    CLAUSE = "clause"
    NONE = "none"


@dataclass(frozen=True)
class PauseBoundary:
    """Classification of the boundary between unit ``index`` and ``index + 1``."""

    index: int
    left_unit_index: int
    right_unit_index: int
    gap_samples: int
    gap_s: float
    silence_ratio: float | None
    protected: bool
    category: PauseCategory
    reason: str = ""


@dataclass(frozen=True)
class PauseAnalysis:
    boundaries: tuple[PauseBoundary, ...]
    vad_available: bool
    warning: str | None = None

    @property
    def categories(self) -> tuple[PauseCategory, ...]:
        return tuple(boundary.category for boundary in self.boundaries)


def classify_pause(
    gap_samples: int,
    silence_ratio: float | None,
    config: PauseConfig | None = None,
    *,
    protected: bool = False,
    vad_available: bool = True,
) -> PauseCategory:
    """Classify one gap by the design 7.3 threshold table.

    ``silence_ratio=None`` (or ``vad_available=False``) degrades to gap-only
    classification. A boundary inside a protected text span is always NONE.
    """
    if isinstance(gap_samples, bool) or not isinstance(gap_samples, int):
        raise TypeError("gap_samples 必须是整数")
    if gap_samples < 0:
        raise ValueError("gap_samples 不能为负")
    cfg = config if config is not None else PauseConfig()
    if protected:
        return PauseCategory.NONE
    gap_s = gap_samples / SAMPLE_RATE
    use_silence = vad_available and silence_ratio is not None
    if use_silence:
        assert silence_ratio is not None
        sufficiently_silent = silence_ratio >= cfg.min_silence_ratio
        if not sufficiently_silent:
            return PauseCategory.NONE
    if gap_s >= cfg.sentence_s:
        return PauseCategory.SENTENCE
    if gap_s >= cfg.clause_s:
        return PauseCategory.CLAUSE
    return PauseCategory.NONE


def classify_pauses(
    units: Sequence[AlignedUnit],
    text: str,
    vad: VadResult | None = None,
    *,
    config: PauseConfig | None = None,
    protected_spans: Sequence[ProtectedSpan] | None = None,
) -> PauseAnalysis:
    """Classify every adjacent-unit boundary (including chunk boundaries)."""
    cfg = config if config is not None else PauseConfig()
    unit_list = list(units)
    spans = (
        tuple(protected_spans)
        if protected_spans is not None
        else find_protected_spans(text)
    )
    vad_available = vad is not None and vad.available
    warning: str | None = None
    if not vad_available:
        warning = VAD_UNAVAILABLE_WARNING
        logger.warning(VAD_UNAVAILABLE_WARNING)

    boundaries: list[PauseBoundary] = []
    for index in range(max(0, len(unit_list) - 1)):
        left = unit_list[index]
        right = unit_list[index + 1]
        gap_samples = right.start_sample - left.end_sample
        if gap_samples < 0:
            raise ValueError(
                f"第 {index} 与 {index + 1} 个对齐单元时间重叠：{left.end_sample} > {right.start_sample}"
            )
        ratio: float | None = None
        if vad_available:
            assert vad is not None
            total = vad.total_samples
            start = max(0, min(left.end_sample, total))
            end = max(start, min(right.start_sample, total))
            ratio = vad.silence_ratio(start, end)
        protected = is_boundary_protected(spans, left.char_end, right.char_start)
        category = classify_pause(
            gap_samples,
            ratio,
            cfg,
            protected=protected,
            vad_available=vad_available,
        )
        if protected:
            reason = "boundary inside protected span"
        elif not vad_available:
            reason = "gap-only (VAD unavailable)"
        elif category is PauseCategory.NONE and ratio is not None and ratio < cfg.min_silence_ratio:
            reason = "silence ratio below threshold"
        else:
            reason = category.value
        boundaries.append(
            PauseBoundary(
                index=index,
                left_unit_index=index,
                right_unit_index=index + 1,
                gap_samples=gap_samples,
                gap_s=gap_samples / SAMPLE_RATE,
                silence_ratio=ratio,
                protected=protected,
                category=category,
                reason=reason,
            )
        )
    return PauseAnalysis(
        boundaries=tuple(boundaries),
        vad_available=vad_available,
        warning=warning,
    )


__all__ = [
    "VAD_UNAVAILABLE_WARNING",
    "PauseAnalysis",
    "PauseBoundary",
    "PauseCategory",
    "classify_pause",
    "classify_pauses",
]
