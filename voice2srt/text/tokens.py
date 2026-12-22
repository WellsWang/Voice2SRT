"""Text and protected-span scanning (design 9.2, 9.5).

Scans raw transcript text together with aligned units. Protected spans cover
numbers, decimals, thousands groups, times/dates, phone/model identifiers and
common English abbreviations so their internal punctuation is never treated
as sentence punctuation. The remaining text is split into aligned word tokens,
whitespace, punctuation tokens and literal characters; concatenating token
texts always reproduces the original text exactly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from voice2srt.core.models import AlignedUnit

DEFAULT_ABBREVIATIONS: tuple[str, ...] = (
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "Prof.",
    "St.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "U.S.",
    "No.",
    "A.M.",
    "P.M.",
)

_COMMA_CHARS = frozenset("，,")
_PERIOD_CHARS = frozenset("。.．｡")
_TERMINAL_CHARS = frozenset("？?！!")
_OPEN_QUOTE_CHARS = frozenset("“‘（(【[《<「『〔{")
_CLOSE_QUOTE_CHARS = frozenset("”’）)】]》>」』〕}")
_ELLIPSIS_CHARS = frozenset("…⋯")

# Protected patterns in priority order (longer/more specific matches win when
# overlapping). All use ASCII-alnum lookarounds so adjacent Chinese text works.
_NUMERIC_LOOKBEHIND = r"(?<![A-Za-z0-9])"
_NUMERIC_LOOKAHEAD = r"(?![A-Za-z0-9])"
_STATIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "version",
        re.compile(
            _NUMERIC_LOOKBEHIND
            + r"(?:[A-Za-z]{1,4}\d+(?:\.\d+){1,}|[vV]?\d+(?:\.\d+){2,})"
            + r"(?:[-+][0-9A-Za-z.-]+)?"
            + _NUMERIC_LOOKAHEAD
        ),
    ),
    (
        "date",
        re.compile(r"(?<!\d)\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\d)"),
    ),
    (
        "phone",
        re.compile(_NUMERIC_LOOKBEHIND + r"\d+(?:-\d+){1,}" + _NUMERIC_LOOKAHEAD),
    ),
    (
        "thousands",
        re.compile(
            _NUMERIC_LOOKBEHIND
            + r"\d{1,3}(?:,\d{3})+(?:\.\d+)?[%％]?"
            + _NUMERIC_LOOKAHEAD
        ),
    ),
    (
        "decimal",
        re.compile(
            _NUMERIC_LOOKBEHIND
            + r"\d+\.\d+[%％]?"
            + _NUMERIC_LOOKAHEAD
        ),
    ),
    (
        "ratio",
        re.compile(r"(?<![A-Za-z0-9:])\d{1,3}(?::\d{1,3}){1,2}(?![A-Za-z0-9:])"),
    ),
    (
        "model",
        re.compile(
            _NUMERIC_LOOKBEHIND
            + r"(?:[A-Za-z]+\d+[A-Za-z0-9]*|\d+[A-Za-z]+[A-Za-z0-9]*|[A-Za-z]+-\d+|\d+-[A-Za-z]+)"
            + _NUMERIC_LOOKAHEAD
        ),
    ),
)


class TokenKind(StrEnum):
    WORD = "word"
    PUNCT = "punct"
    SPACE = "space"
    LITERAL = "literal"


class PunctuationKind(StrEnum):
    COMMA = "comma"  # sentence-level comma: ， ,
    PERIOD = "period"  # sentence-level period: 。 . ． ｡
    TERMINAL = "terminal"  # always preserved terminal: ？ ? ！ !
    ELLIPSIS = "ellipsis"  # … / ... runs
    OPEN_QUOTE = "open_quote"  # opening quote or bracket
    CLOSE_QUOTE = "close_quote"  # closing quote or bracket
    OTHER = "other"  # 、；：—–- etc., always preserved


@dataclass(frozen=True)
class ProtectedSpan:
    """A half-open protected character interval ``[start, end)``."""

    start: int
    end: int
    kind: str
    text: str

    def __post_init__(self) -> None:
        if isinstance(self.start, bool) or not isinstance(self.start, int):
            raise TypeError("ProtectedSpan.start 必须是整数")
        if isinstance(self.end, bool) or not isinstance(self.end, int):
            raise TypeError("ProtectedSpan.end 必须是整数")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("ProtectedSpan 区间无效")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("ProtectedSpan.kind 不能为空")
        if not isinstance(self.text, str):
            raise TypeError("ProtectedSpan.text 必须是字符串")


@dataclass(frozen=True)
class TextToken:
    kind: TokenKind
    text: str
    char_start: int
    char_end: int
    punct_kind: PunctuationKind | None = None
    protected: bool = False
    unit_index: int | None = None
    start_sample: int | None = None
    end_sample: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TokenKind):
            raise TypeError("TextToken.kind 必须是 TokenKind")
        if not isinstance(self.text, str):
            raise TypeError("TextToken.text 必须是字符串")
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("TextToken 字符区间无效")
        if self.kind is TokenKind.PUNCT and self.punct_kind is None:
            raise ValueError("标点 token 必须设置 punct_kind")
        if self.kind is not TokenKind.PUNCT and self.punct_kind is not None:
            raise ValueError("非标点 token 不能设置 punct_kind")

    @property
    def is_word(self) -> bool:
        return self.kind is TokenKind.WORD

    @property
    def is_punct(self) -> bool:
        return self.kind is TokenKind.PUNCT

    @property
    def is_space(self) -> bool:
        return self.kind is TokenKind.SPACE


@dataclass(frozen=True)
class ScannedText:
    text: str
    tokens: tuple[TextToken, ...]
    protected_spans: tuple[ProtectedSpan, ...]
    units: tuple[AlignedUnit, ...] = ()

    def unit_tokens(self) -> tuple[TextToken, ...]:
        words = [token for token in self.tokens if token.kind is TokenKind.WORD and token.unit_index is not None]
        words.sort(key=lambda token: token.unit_index or 0)
        return tuple(words)

    def boundary_is_protected(self, left_unit_index: int, right_unit_index: int) -> bool:
        if not (0 <= left_unit_index < len(self.units)) or not (0 <= right_unit_index < len(self.units)):
            raise IndexError("对齐单元序号超出范围")
        left = self.units[left_unit_index]
        right = self.units[right_unit_index]
        return is_boundary_protected(self.protected_spans, left.char_end, right.char_start)


def contains_han(text: str) -> bool:
    """True when ``text`` contains a CJK unified/compatibility ideograph."""
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x20000 <= code <= 0x2A6DF
            or 0x2A700 <= code <= 0x2B73F
            or 0x2B740 <= code <= 0x2B81F
            or 0x2B820 <= code <= 0x2CEAF
            or 0xF900 <= code <= 0xFAFF
        ):
            return True
    return False


def _abbreviation_pattern(abbreviations: Iterable[str]) -> re.Pattern[str] | None:
    entries = sorted({str(item).strip() for item in abbreviations if str(item).strip()}, key=len, reverse=True)
    if not entries:
        return None
    alternation = "|".join(re.escape(item) for item in entries)
    return re.compile(r"(?<![A-Za-z])(?:" + alternation + r")(?![A-Za-z])", re.IGNORECASE)


def find_protected_spans(
    text: str,
    *,
    abbreviations: Iterable[str] = DEFAULT_ABBREVIATIONS,
) -> tuple[ProtectedSpan, ...]:
    """Find non-overlapping protected spans in ``text`` in priority order."""
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    candidates: list[tuple[int, int, str, int]] = []
    priority = 0
    abbreviation_pattern = _abbreviation_pattern(abbreviations)
    if abbreviation_pattern is not None:
        for match in abbreviation_pattern.finditer(text):
            candidates.append((match.start(), match.end(), "abbreviation", priority))
        priority += 1
    for kind, pattern in _STATIC_PATTERNS:
        for match in pattern.finditer(text):
            if match.end() > match.start():
                candidates.append((match.start(), match.end(), kind, priority))
        priority += 1
    # Earlier start first; for the same start prefer longer match then higher priority.
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[3]))
    spans: list[ProtectedSpan] = []
    last_end = 0
    for start, end, kind, _priority in candidates:
        if start < last_end:
            continue
        spans.append(ProtectedSpan(start=start, end=end, kind=kind, text=text[start:end]))
        last_end = end
    return tuple(spans)


def _abbreviation_spans_match(text: str, spans: Sequence[ProtectedSpan], start: int, end: int) -> bool:
    return any(span.start <= start and end <= span.end for span in spans)


def classify_punctuation_char(ch: str, *, previous_char: str = "") -> PunctuationKind:
    """Classify one unprotected punctuation character (straight quotes need context)."""
    if ch in _COMMA_CHARS:
        return PunctuationKind.COMMA
    if ch in _PERIOD_CHARS:
        return PunctuationKind.PERIOD
    if ch in _TERMINAL_CHARS:
        return PunctuationKind.TERMINAL
    if ch in _ELLIPSIS_CHARS:
        return PunctuationKind.ELLIPSIS
    if ch in _OPEN_QUOTE_CHARS:
        return PunctuationKind.OPEN_QUOTE
    if ch in _CLOSE_QUOTE_CHARS:
        return PunctuationKind.CLOSE_QUOTE
    if ch in ("\"", "'"):
        # Decide opening vs closing by the preceding non-space character.
        previous = previous_char
        if not previous or previous.isspace() or previous in _OPEN_QUOTE_CHARS or previous in "，。；：、！？!?.,;:—–-":
            return PunctuationKind.OPEN_QUOTE
        return PunctuationKind.CLOSE_QUOTE
    return PunctuationKind.OTHER


def _protected_covering(spans: Sequence[ProtectedSpan], position: int) -> ProtectedSpan | None:
    for span in spans:
        if span.start <= position < span.end:
            return span
    return None


def scan_text(
    text: str,
    units: Sequence[AlignedUnit] = (),
    *,
    abbreviations: Iterable[str] = DEFAULT_ABBREVIATIONS,
) -> ScannedText:
    """Tokenize ``text`` aligned to ``units`` and mark protected spans.

    When units are supplied, each unit becomes exactly one WORD token whose
    text is the original raw character slice ``text[char_start:char_end]``
    (preserving internal protected symbols such as ``ASR-33`` / ``3.14``).
    """
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    unit_tuple = tuple(units)
    spans = find_protected_spans(text, abbreviations=abbreviations)
    unit_by_start: dict[int, tuple[int, AlignedUnit]] = {}
    previous_end = -1
    for index, unit in enumerate(unit_tuple):
        if unit.char_start < 0 or unit.char_end <= unit.char_start or unit.char_end > len(text):
            raise ValueError(f"第 {index} 个对齐单元的字符区间超出文本范围")
        if unit.char_start < previous_end:
            raise ValueError(f"第 {index} 个对齐单元的字符区间与前一个单元重叠或乱序")
        previous_end = unit.char_end
        unit_by_start[unit.char_start] = (index, unit)

    tokens: list[TextToken] = []
    position = 0
    length = len(text)
    while position < length:
        unit_entry = unit_by_start.get(position)
        if unit_entry is not None:
            index, unit = unit_entry
            raw = text[unit.char_start : unit.char_end]
            tokens.append(
                TextToken(
                    kind=TokenKind.WORD,
                    text=raw,
                    char_start=unit.char_start,
                    char_end=unit.char_end,
                    protected=_abbreviation_spans_match(text, spans, unit.char_start, unit.char_end),
                    unit_index=index,
                    start_sample=unit.start_sample,
                    end_sample=unit.end_sample,
                )
            )
            position = unit.char_end
            continue
        span = _protected_covering(spans, position)
        if span is not None:
            next_unit_start = length
            for unit_start in unit_by_start:
                if unit_start > position and unit_start < next_unit_start:
                    next_unit_start = unit_start
            end = min(span.end, next_unit_start, length)
            tokens.append(
                TextToken(
                    kind=TokenKind.LITERAL,
                    text=text[position:end],
                    char_start=position,
                    char_end=end,
                    protected=True,
                )
            )
            position = end
            continue
        ch = text[position]
        if ch.isspace():
            start = position
            while position < length and text[position].isspace() and position not in unit_by_start:
                position += 1
            tokens.append(
                TextToken(
                    kind=TokenKind.SPACE,
                    text=text[start:position],
                    char_start=start,
                    char_end=position,
                )
            )
            continue
        if ch in _ELLIPSIS_CHARS:
            start = position
            while position < length and text[position] in _ELLIPSIS_CHARS:
                position += 1
            tokens.append(
                TextToken(
                    kind=TokenKind.PUNCT,
                    text=text[start:position],
                    char_start=start,
                    char_end=position,
                    punct_kind=PunctuationKind.ELLIPSIS,
                )
            )
            continue
        if ch == "." and text.startswith("...", position):
            start = position
            while position < length and text[position] == ".":
                position += 1
            tokens.append(
                TextToken(
                    kind=TokenKind.PUNCT,
                    text=text[start:position],
                    char_start=start,
                    char_end=position,
                    punct_kind=PunctuationKind.ELLIPSIS,
                )
            )
            continue
        # Uncovered letters/digits/apostrophes are preserved as literal text.
        if ch.isalnum() or ch == "'":
            start = position
            while position < length and (text[position].isalnum() or text[position] == "'"):
                if position != start and position in unit_by_start:
                    break
                position += 1
            tokens.append(
                TextToken(
                    kind=TokenKind.LITERAL,
                    text=text[start:position],
                    char_start=start,
                    char_end=position,
                    protected=False,
                )
            )
            continue
        previous_char = text[position - 1] if position > 0 else ""
        punct_kind = classify_punctuation_char(ch, previous_char=previous_char)
        tokens.append(
            TextToken(
                kind=TokenKind.PUNCT,
                text=ch,
                char_start=position,
                char_end=position + 1,
                punct_kind=punct_kind,
            )
        )
        position += 1

    # Defensive invariant: tokens must cover the entire text exactly.
    assert "".join(token.text for token in tokens) == text
    return ScannedText(
        text=text,
        tokens=tuple(tokens),
        protected_spans=spans,
        units=unit_tuple,
    )


def is_boundary_protected(
    protected_spans: Sequence[ProtectedSpan],
    left_char_end: int,
    right_char_start: int,
) -> bool:
    """True when the boundary between two units falls inside a protected span."""
    points = (left_char_end, right_char_start)
    for span in protected_spans:
        for point in points:
            if span.start < point < span.end:
                return True
    return False


__all__ = [
    "DEFAULT_ABBREVIATIONS",
    "ProtectedSpan",
    "PunctuationKind",
    "ScannedText",
    "TextToken",
    "TokenKind",
    "classify_punctuation_char",
    "contains_han",
    "find_protected_spans",
    "is_boundary_protected",
    "scan_text",
]
