"""Display-width measurement and line wrapping (design 10.3).

Display width is measured in half-width cells: CJK/fullwidth characters are
2 cells, ASCII/Latin characters 1 cell. A line containing any wide character
uses ``cjk_line_width * 2`` cells (16 fullwidth chars by default); a pure
Latin line uses ``latin_line_width`` cells (42 by default).

Wrapping returns at most ``LayoutConfig.max_lines`` lines. If the text cannot
fit, ``WrapResult.fits`` is False and the segmenter must split the cue
further rather than compress widths or truncate text.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from voice2srt.config import LayoutConfig
from voice2srt.text.tokens import DEFAULT_ABBREVIATIONS, ProtectedSpan, find_protected_spans

LINE_START_FORBIDDEN = frozenset("，。、；：？！）》】”’…．,.;:?!)]}｡」』〉")
LINE_END_FORBIDDEN = frozenset("（《【“‘([{「『〔")
_PREFERRED_AFTER_PUNCT = frozenset("，,。.；;：:、！!？?…")


@dataclass(frozen=True)
class WrapResult:
    lines: tuple[str, ...]
    fits: bool
    line_spans: tuple[tuple[int, int], ...] = ()

    @property
    def line_count(self) -> int:
        return len(self.lines)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF  # kana
        or 0xAC00 <= code <= 0xD7AF  # hangul
    )


def char_display_width(ch: str) -> int:
    if not ch or unicodedata.combining(ch):
        return 0
    category = unicodedata.category(ch)
    if category.startswith("M") or category == "Cf":
        return 0
    if category.startswith("C"):
        return 0 if ch not in "\t" else 4
    east_asian = unicodedata.east_asian_width(ch)
    if east_asian in ("W", "F", "A") or _is_cjk(ch):
        return 2
    return 1


def display_width(text: str) -> int:
    return sum(char_display_width(ch) for ch in text)


def contains_wide_char(text: str) -> bool:
    return any(char_display_width(ch) == 2 for ch in text)


def line_width_limit(text: str, config: LayoutConfig | None = None) -> int:
    cfg = config if config is not None else LayoutConfig()
    if contains_wide_char(text):
        return cfg.cjk_line_width * 2
    return cfg.latin_line_width


def _line_fits(text: str, config: LayoutConfig) -> bool:
    return display_width(text) <= line_width_limit(text, config)


def _is_word_char(ch: str) -> bool:
    if ch == "'":
        return True
    if _is_cjk(ch):
        return False
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def _valid_break_positions(text: str, protected_spans: tuple[ProtectedSpan, ...]) -> list[int]:
    positions: list[int] = []
    for position in range(1, len(text)):
        if any(span.start < position < span.end for span in protected_spans):
            continue
        previous = text[position - 1]
        following = text[position]
        if _is_word_char(previous) and _is_word_char(following):
            continue
        if previous in ".…" and following in ".…":
            continue
        if following in LINE_START_FORBIDDEN:
            continue
        if previous in LINE_END_FORBIDDEN:
            continue
        positions.append(position)
    return positions


def _is_preferred_break(text: str, position: int) -> bool:
    previous = text[position - 1]
    following = text[position]
    return (
        previous.isspace()
        or following.isspace()
        or previous in _PREFERRED_AFTER_PUNCT
    )


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _segment_line(text: str, start: int, end: int, config: LayoutConfig) -> tuple[int, int, str, int] | None:
    trimmed_start, trimmed_end = _trim_span(text, start, end)
    if trimmed_end <= trimmed_start:
        return None
    line_text = text[trimmed_start:trimmed_end]
    if not _line_fits(line_text, config):
        return None
    return trimmed_start, trimmed_end, line_text, display_width(line_text)


def wrap_text(
    text: str,
    config: LayoutConfig | None = None,
    *,
    abbreviations=DEFAULT_ABBREVIATIONS,
    protected_spans: tuple[ProtectedSpan, ...] | None = None,
) -> WrapResult:
    """Wrap one cue's text into at most ``config.max_lines`` balanced lines.

    ``line_spans`` are character spans into the input ``text`` for each line,
    allowing callers to filter punctuation tokens while keeping line breaks.
    """
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    if "\n" in text or "\r" in text:
        raise ValueError("wrap_text 只接受不含换行的单行文本")
    cfg = config if config is not None else LayoutConfig()
    if cfg.max_lines < 1:
        return WrapResult(lines=(), fits=False)
    start, end = _trim_span(text, 0, len(text))
    if end <= start:
        return WrapResult(lines=(), fits=False)
    trimmed = text[start:end]
    if _line_fits(trimmed, cfg):
        return WrapResult(lines=(trimmed,), fits=True, line_spans=((start, end),))
    if cfg.max_lines == 1:
        return WrapResult(lines=(), fits=False)

    spans = (
        protected_spans
        if protected_spans is not None
        else find_protected_spans(text, abbreviations=abbreviations)
    )
    break_positions = [
        position
        for position in _valid_break_positions(text, spans)
        if start < position < end
    ]
    if not break_positions:
        return WrapResult(lines=(), fits=False)
    positions = [start] + break_positions + [end]
    total_width = display_width(trimmed)
    ideal = total_width

    for line_count in range(2, cfg.max_lines + 1):
        target = ideal / line_count
        # states[(index, lines)] = (cost tuple, previous index)
        states: dict[tuple[int, int], tuple[tuple[int, float], int]] = {(0, 0): ((0, 0.0), -1)}
        for lines_used in range(1, line_count + 1):
            for end_index in range(1, len(positions)):
                is_internal_end = end_index < len(positions) - 1
                break_penalty = (
                    0
                    if not is_internal_end or _is_preferred_break(text, positions[end_index])
                    else 1
                )
                best: tuple[tuple[int, float], int] | None = None
                for start_index in range(0, end_index):
                    previous_state = states.get((start_index, lines_used - 1))
                    if previous_state is None:
                        continue
                    segment = _segment_line(
                        text, positions[start_index], positions[end_index], cfg
                    )
                    if segment is None:
                        continue
                    _s, _e, _line_text, width = segment
                    previous_cost, _previous_index = previous_state
                    new_cost = (
                        previous_cost[0] + break_penalty,
                        previous_cost[1] + (width - target) ** 2,
                    )
                    if best is None or new_cost < best[0]:
                        best = (new_cost, start_index)
                if best is not None:
                    states[(end_index, lines_used)] = best
        final_key = (len(positions) - 1, line_count)
        if final_key not in states:
            continue
        # Reconstruct line end indices.
        end_indices: list[int] = []
        current_index, current_lines = final_key
        while current_lines > 0:
            end_indices.append(current_index)
            _cost, previous_index = states[(current_index, current_lines)]
            current_index = previous_index
            current_lines -= 1
        end_indices.reverse()
        lines: list[str] = []
        line_spans: list[tuple[int, int]] = []
        previous_position = start
        for end_index in end_indices:
            line_start, line_end = _trim_span(text, previous_position, positions[end_index])
            lines.append(text[line_start:line_end])
            line_spans.append((line_start, line_end))
            previous_position = positions[end_index]
        return WrapResult(lines=tuple(lines), fits=True, line_spans=tuple(line_spans))

    return WrapResult(lines=(), fits=False)


__all__ = [
    "LINE_END_FORBIDDEN",
    "LINE_START_FORBIDDEN",
    "WrapResult",
    "char_display_width",
    "contains_wide_char",
    "display_width",
    "line_width_limit",
    "wrap_text",
]
