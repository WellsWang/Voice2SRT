"""Alignment result validation (design 8.2).

Checks every chunk result before it is accepted:
1. every unit lies in ``[0, chunk_length_samples]``;
2. times are non-negative, non-decreasing, and adjacent units do not overlap
   (zero-duration units are legal; they are not stretched);
3. all non-punctuation characters of the raw chunk text are covered in order,
   with no dropped, duplicated or invented tokens.

No silent fallback (such as averaging time across characters) is ever applied.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from voice2srt.align.mapping import is_alignment_kept_char, normalize_alignment_text
from voice2srt.core.errors import AlignmentError
from voice2srt.core.models import AlignedUnit


class AlignmentValidationError(AlignmentError):
    """One chunk's alignment units failed validation."""

    def __init__(self, reason: str, *, chunk_index: int = 0) -> None:
        self.reason = reason
        self.chunk_index = chunk_index
        super().__init__(f"分块 {chunk_index} 对齐校验失败：{reason}")


@dataclass(frozen=True)
class AlignmentReport:
    unit_count: int
    kept_chars: int
    covered_kept_chars: int


def _fail(reason: str, chunk_index: int) -> AlignmentValidationError:
    raise AlignmentValidationError(reason, chunk_index=chunk_index)


def validate_alignment(
    units: Sequence[AlignedUnit],
    text: str,
    chunk_length_samples: int,
    *,
    chunk_index: int = 0,
) -> AlignmentReport:
    """Validate local alignment units against raw text and chunk length.

    Raises :class:`AlignmentValidationError` with a readable reason on failure.
    """
    if isinstance(chunk_length_samples, bool) or not isinstance(chunk_length_samples, int):
        raise TypeError("chunk_length_samples 必须是整数")
    if chunk_length_samples <= 0:
        _fail("分块音频长度无效", chunk_index)

    kept: list[tuple[int, str]] = [
        (index, ch) for index, ch in enumerate(text) if is_alignment_kept_char(ch)
    ]
    unit_list = list(units)
    if not kept:
        if unit_list:
            _fail(f"文本没有可对齐的词元，但返回了 {len(unit_list)} 个对齐单元", chunk_index)
        return AlignmentReport(unit_count=0, kept_chars=0, covered_kept_chars=0)

    kept_position_by_index = {orig_idx: pos for pos, (orig_idx, _) in enumerate(kept)}
    cursor = 0
    previous_start = -1
    previous_end = 0
    for unit_index, unit in enumerate(unit_list):
        if not isinstance(unit, AlignedUnit):
            _fail(f"第 {unit_index} 个对齐单元类型无效", chunk_index)
        # 1/2. Time range, order and non-overlap (zero duration allowed).
        if unit.start_sample < 0 or unit.end_sample < unit.start_sample:
            _fail(f"第 {unit_index} 个单元时间范围无效（{unit.start_sample}→{unit.end_sample}）", chunk_index)
        if unit.end_sample > chunk_length_samples:
            _fail(
                f"第 {unit_index} 个单元超出分块音频范围（{unit.end_sample} > {chunk_length_samples}）",
                chunk_index,
            )
        if unit_index > 0:
            if unit.start_sample < previous_start:
                _fail(
                    f"时间轴未单调（第 {unit_index} 个单元起点 {unit.start_sample} < {previous_start}）",
                    chunk_index,
                )
            if unit.start_sample < previous_end:
                _fail(
                    f"相邻单元时间重叠（第 {unit_index} 个单元起点 {unit.start_sample} < 前单元终点 {previous_end}）",
                    chunk_index,
                )
        previous_start = unit.start_sample
        previous_end = unit.end_sample

        # 3. Character coverage and token order/content.
        if unit.char_start < 0 or unit.char_end <= unit.char_start or unit.char_end > len(text):
            _fail(
                f"第 {unit_index} 个单元字符区间无效（[{unit.char_start}, {unit.char_end})，文本长度 {len(text)}）",
                chunk_index,
            )
        unit_norm = normalize_alignment_text(unit.text)
        if not unit_norm:
            _fail(f"第 {unit_index} 个单元不含可对齐字符：{unit.text!r}", chunk_index)
        range_refs = [(idx, ch) for idx, ch in kept if unit.char_start <= idx < unit.char_end]
        if not range_refs:
            _fail(
                f"第 {unit_index} 个单元字符区间不含非标点字符：{unit.text!r}",
                chunk_index,
            )
        raw_norm = "".join(ch for _, ch in range_refs)
        if raw_norm != unit_norm:
            _fail(
                f"第 {unit_index} 个单元文本与原文字符不一致：{unit.text!r} vs {raw_norm!r}",
                chunk_index,
            )
        first_position = kept_position_by_index[range_refs[0][0]]
        if first_position < cursor:
            _fail(f"第 {unit_index} 个单元重复覆盖已对齐字符：{unit.text!r}", chunk_index)
        if first_position > cursor:
            _fail(
                f"第 {unit_index} 个单元之前遗漏了 {first_position - cursor} 个非标点字符",
                chunk_index,
            )
        cursor += len(unit_norm)

    if cursor != len(kept):
        _fail(f"未覆盖全部非标点词元（已覆盖 {cursor}/{len(kept)} 个字符）", chunk_index)
    return AlignmentReport(unit_count=len(unit_list), kept_chars=len(kept), covered_kept_chars=cursor)


__all__ = ["AlignmentReport", "AlignmentValidationError", "validate_alignment"]
