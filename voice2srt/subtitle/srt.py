"""Sample-accurate time helpers and SRT serialization.

All pipeline timing is expressed in integer samples at 16 kHz. Milliseconds
are derived only here, once, using integer round-half-up arithmetic, so no
floating-point drift can accumulate across a long recording.
"""

from __future__ import annotations

import operator
import os
from dataclasses import dataclass, replace
from pathlib import Path

from voice2srt.core.errors import (
    OutputExistsError,
    OutputWriteError,
    SrtValidationError,
)

SRT_SAMPLE_RATE = 16_000
_MS_ROUNDING_HALF = SRT_SAMPLE_RATE // 2

# UTF-8 with BOM, CRLF line endings (design 10.5).
_SRT_ENCODING = "utf-8-sig"
_SRT_NEWLINE = "\r\n"


def _as_int(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} 必须是整数，不能是布尔值")
    try:
        return operator.index(value)  # type: ignore[arg-type,return-value]
    except TypeError as exc:
        raise TypeError(f"{name} 必须是整数") from exc


def samples_to_ms(samples: int) -> int:
    """Convert 16 kHz sample index to milliseconds, rounding 0.5 ms up."""
    count = _as_int("samples", samples)
    if count < 0:
        raise ValueError("samples 不能为负数")
    return (count * 1000 + _MS_ROUNDING_HALF) // SRT_SAMPLE_RATE


def format_timestamp(ms: int) -> str:
    """Format non-negative milliseconds as ``HH:MM:SS,mmm`` (hours not capped)."""
    value = _as_int("ms", ms)
    if value < 0:
        raise ValueError("时间不能为负数")
    hours, remainder = divmod(value, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


# Alias used in some design notes; keep one canonical implementation.
ms_to_timestamp = format_timestamp


@dataclass(frozen=True)
class SrtCue:
    """One subtitle cue (no index; the writer numbers cues from 1)."""

    start_ms: int
    end_ms: int
    lines: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_ms", _as_int("start_ms", self.start_ms))
        object.__setattr__(self, "end_ms", _as_int("end_ms", self.end_ms))
        if isinstance(self.lines, str):
            raise TypeError("lines 必须是行的序列，不能直接传字符串")
        object.__setattr__(self, "lines", tuple(self.lines))

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @classmethod
    def from_text(cls, start_ms: int, end_ms: int, text: str) -> "SrtCue":
        """Build a cue from display text, normalizing newlines and outer blank lines.

        Trailing spaces/tabs are stripped from every line; surrounding blank
        lines are dropped. Internal blank lines are kept so validation can
        reject them explicitly instead of silently changing the text.
        """
        if not isinstance(text, str):
            raise TypeError("text 必须是字符串")
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip(" \t") for line in normalized.split("\n")]
        start = 0
        end = len(lines)
        while start < end and not lines[start].strip():
            start += 1
        while end > start and not lines[end - 1].strip():
            end -= 1
        return cls(start_ms, end_ms, tuple(lines[start:end]))


def validate_cues(cues: "tuple[SrtCue, ...] | list[SrtCue]", total_ms: int) -> None:
    """Validate all SRT cue invariants (design 10.4), raising on the first violation."""
    total = _as_int("total_ms", total_ms)
    if total <= 0:
        raise SrtValidationError("音频总时长必须大于 0 毫秒")
    items = tuple(cues)
    if not items:
        raise SrtValidationError("没有可写出的字幕条")

    previous_end = 0
    for index, cue in enumerate(items, start=1):
        if not isinstance(cue, SrtCue):
            raise SrtValidationError(f"第 {index} 条不是 SrtCue 对象")
        start_ms, end_ms = cue.start_ms, cue.end_ms
        if start_ms < 0:
            raise SrtValidationError(f"第 {index} 条起始时间为负：{start_ms}")
        if end_ms > total:
            raise SrtValidationError(
                f"第 {index} 条结束时间 {end_ms} ms 超出音频总时长 {total} ms"
            )
        if end_ms <= start_ms:
            raise SrtValidationError(
                f"第 {index} 条结束时间必须大于起始时间：{start_ms} -> {end_ms}"
            )
        if start_ms < previous_end:
            raise SrtValidationError(
                f"第 {index} 条与上一条重叠：上一条结束 {previous_end} ms，本条起始 {start_ms} ms"
            )
        if not cue.lines:
            raise SrtValidationError(f"第 {index} 条字幕文本为空")
        for line_no, line in enumerate(cue.lines, start=1):
            if not isinstance(line, str):
                raise SrtValidationError(f"第 {index} 条第 {line_no} 行不是字符串")
            if "\r" in line or "\n" in line:
                raise SrtValidationError(f"第 {index} 条第 {line_no} 行包含换行符")
            if not line.strip():
                raise SrtValidationError(f"第 {index} 条第 {line_no} 行为空行")
        previous_end = end_ms


def fit_cue_durations(cues: "tuple[SrtCue, ...] | list[SrtCue]", total_ms: int) -> tuple[SrtCue, ...]:
    """Repair zero-duration cues without moving any speech timestamp arbitrarily.

    Zero-duration cues are extended by 1 ms into the following gap when
    possible; a zero-duration cue at the very end is started 1 ms earlier if
    that does not overlap the previous cue. If neither is possible the cue
    must be merged/adjusted by the segmenter, so :class:`SrtValidationError`
    is raised. All other invariants are checked by :func:`validate_cues`.
    """
    total = _as_int("total_ms", total_ms)
    if total <= 0:
        raise SrtValidationError("音频总时长必须大于 0 毫秒")
    items = list(cues)
    if not items:
        raise SrtValidationError("没有可写出的字幕条")

    repaired: list[SrtCue] = []
    for index, cue in enumerate(items):
        if not isinstance(cue, SrtCue):
            raise SrtValidationError(f"第 {index + 1} 条不是 SrtCue 对象")
        if cue.end_ms < cue.start_ms:
            raise SrtValidationError(
                f"第 {index + 1} 条结束时间早于起始时间：{cue.start_ms} -> {cue.end_ms}"
            )
        if cue.end_ms == cue.start_ms:
            previous_end = repaired[-1].end_ms if repaired else 0
            next_start = items[index + 1].start_ms if index + 1 < len(items) else total
            if cue.start_ms < 0 or cue.start_ms > total:
                raise SrtValidationError(f"第 {index + 1} 条起始时间超出音频范围")
            if cue.start_ms + 1 <= next_start and cue.start_ms + 1 <= total:
                cue = replace(cue, end_ms=cue.start_ms + 1)
            elif cue.start_ms - 1 >= previous_end and cue.start_ms - 1 >= 0:
                cue = replace(cue, start_ms=cue.start_ms - 1)
            else:
                raise SrtValidationError(
                    f"第 {index + 1} 条为零时长且前后无空间修复，请在切分阶段合并或调整"
                )
        repaired.append(cue)

    result = tuple(repaired)
    validate_cues(result, total)
    return result


@dataclass(frozen=True)
class WriteResult:
    """Metadata returned after a successful atomic SRT write."""

    path: Path
    cue_count: int
    bytes_written: int


class SrtWriter:
    """Serialize cues to SRT and write atomically with UTF-8 BOM + CRLF."""

    @staticmethod
    def serialize(cues: "tuple[SrtCue, ...] | list[SrtCue]", total_ms: int) -> bytes:
        """Return the encoded SRT bytes; raises :class:`SrtValidationError` on bad cues."""
        items = tuple(cues)
        validate_cues(items, total_ms)
        blocks: list[str] = []
        for index, cue in enumerate(items, start=1):
            lines = [
                str(index),
                f"{format_timestamp(cue.start_ms)} --> {format_timestamp(cue.end_ms)}",
                *(line.rstrip(" \t") for line in cue.lines),
            ]
            blocks.append(_SRT_NEWLINE.join(lines))
        payload = (_SRT_NEWLINE * 2).join(blocks) + _SRT_NEWLINE * 2
        return payload.encode(_SRT_ENCODING)

    @classmethod
    def write(
        cls,
        cues: "tuple[SrtCue, ...] | list[SrtCue]",
        output_path: Path | str,
        total_ms: int,
        *,
        overwrite: bool = False,
        create_parents: bool = True,
    ) -> WriteResult:
        """Validate, serialize and atomically write the SRT file.

        Validation happens before touching the filesystem. If writing or
        replacing fails, the original target (if any) is left unchanged and
        the temporary file is removed. Without ``overwrite=True`` an existing
        target raises :class:`OutputExistsError`; the UI should obtain the
        user's confirmation (see ``prepare_output_target``) beforehand.
        """
        items = tuple(cues)
        data = cls.serialize(items, total_ms)
        path = Path(output_path)

        if path.exists():
            if path.is_dir():
                raise OutputWriteError(path, "输出路径是目录，无法写入")
            if not overwrite:
                raise OutputExistsError(path)

        parent = path.parent
        tmp_path = parent / f".{path.name}.tmp"
        try:
            if create_parents:
                parent.mkdir(parents=True, exist_ok=True)
            elif not parent.is_dir():
                raise OutputWriteError(path, f"输出目录不存在：{parent}")

            try:
                with open(tmp_path, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, path)
            except OSError as exc:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise OutputWriteError(path, str(exc)) from exc
            except BaseException:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        except OutputWriteError:
            raise
        except OSError as exc:
            raise OutputWriteError(path, str(exc)) from exc

        return WriteResult(path=path, cue_count=len(items), bytes_written=len(data))


__all__ = [
    "SRT_SAMPLE_RATE",
    "samples_to_ms",
    "format_timestamp",
    "ms_to_timestamp",
    "SrtCue",
    "validate_cues",
    "fit_cue_durations",
    "WriteResult",
    "SrtWriter",
]
