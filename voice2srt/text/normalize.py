"""Transcript text normalization applied before alignment and subtitle layout.

Two deterministic cleanups requested in UAT:

* Remove meaningless whitespace between Chinese characters and around CJK
  punctuation, while preserving spaces between Latin words and between
  Latin/Chinese text where they are meaningful.
* Convert Chinese numeral runs that follow an English/Latin word (or sit
  between Latin letters, e.g. ``ADM三A``) into Arabic digits, so model output
  such as ``Freedom一百`` / ``ADM三A`` becomes ``Freedom 100`` / ``ADM3A``.

Normalization runs on the ASR text *before* the forced-alignment stage, so
alignment units and character offsets refer to the normalized text. Standalone
Chinese numerals (not adjacent to Latin letters/digits) are left unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from voice2srt.text.tokens import find_protected_spans

_DIGIT_VALUES: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "幺": 1,
}
_SMALL_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000}
_BIG_UNITS: dict[str, int] = {"万": 10_000, "亿": 100_000_000}
_POINT = "点"
_NUMERAL_CHARS = frozenset(_DIGIT_VALUES) | frozenset(_SMALL_UNITS) | frozenset(_BIG_UNITS) | {_POINT}
_NUMERAL_CLASS = "".join(sorted(_NUMERAL_CHARS))

_LATIN_NUMERAL_RE = re.compile(
    r"(?P<latin>[A-Za-z][A-Za-z0-9]*)(?P<gap>[ \t\u3000]*)(?P<num>[" + _NUMERAL_CLASS + r"]+)"
)

# Common Chinese words beginning with a numeral character. A single numeral
# character followed by one of these is usually a lexical word ("一个", "一样",
# "一些") rather than a number ("coding一个游戏" must not become "coding 1个游戏").
_LEXICAL_CONTINUATIONS = frozenset(
    "个样些起直定般边切致下点半会再向时共同概律味阵旦番度体手连"
)

_CJK_PUNCTUATION = frozenset("，。！？、；：“”‘’（）【】《》〈〉「」『』〔〕…—–·．｡")

# Punctuation that can make the forced aligner merge adjacent Latin words when
# it sits directly between them (e.g. "Terminal，Linux" -> one aligned unit).
_ALIGN_SPACING_PUNCT = frozenset("，。！？、；：,.;:!?…⋯")

_HAN_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
)


def is_han_char(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    return any(start <= code <= end for start, end in _HAN_RANGES)


def _is_cjk_punct(ch: str) -> bool:
    return ch in _CJK_PUNCTUATION


def _parse_standard_integer(text: str) -> int | None:
    total = 0
    section = 0
    number = 0
    saw_any = False
    for ch in text:
        if ch in _DIGIT_VALUES:
            number = _DIGIT_VALUES[ch]
            saw_any = True
        elif ch in _SMALL_UNITS:
            unit = _SMALL_UNITS[ch]
            if number == 0:
                if ch != "十":
                    return None
                number = 1
            section += number * unit
            number = 0
            saw_any = True
        elif ch in _BIG_UNITS:
            unit = _BIG_UNITS[ch]
            section += number
            if section == 0:
                section = 1
            total += section * unit
            section = 0
            number = 0
            saw_any = True
        else:
            return None
    if not saw_any:
        return None
    return total + section + number


def chinese_numeral_to_arabic(text: str) -> str | None:
    """Convert a Chinese numeral run to its Arabic digit string.

    Digit sequences without units are read digit by digit (``三三`` → ``33``,
    ``八零三五`` → ``8035``); runs with units use standard integer parsing
    (``一百`` → ``100``, ``十二`` → ``12``). ``点`` starts a digit-by-digit
    fractional part (``三点六四`` → ``3.64``). Returns ``None`` if the text is
    not a valid numeral run.
    """
    if not text or any(ch not in _NUMERAL_CHARS for ch in text):
        return None
    if _POINT in text:
        parts = text.split(_POINT)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return None
        integer_text, fraction_text = parts
        if any(ch not in _DIGIT_VALUES for ch in fraction_text):
            return None
        if any(ch in _SMALL_UNITS or ch in _BIG_UNITS for ch in integer_text):
            integer_value = _parse_standard_integer(integer_text)
            if integer_value is None:
                return None
            integer_digits = str(integer_value)
        else:
            integer_digits = "".join(str(_DIGIT_VALUES[ch]) for ch in integer_text)
        fraction_digits = "".join(str(_DIGIT_VALUES[ch]) for ch in fraction_text)
        return f"{integer_digits}.{fraction_digits}"
    if any(ch in _SMALL_UNITS or ch in _BIG_UNITS for ch in text):
        value = _parse_standard_integer(text)
        return None if value is None else str(value)
    return "".join(str(_DIGIT_VALUES[ch]) for ch in text)


def _latin_numeral_substitute(match: re.Match[str]) -> str:
    original = match.group(0)
    latin = match.group("latin")
    gap = match.group("gap")
    numeral = match.group("num")
    text = match.string
    end = match.end()

    # Trim a trailing lexical numeral character that actually starts a Chinese
    # word after the numeral run (e.g. "AL一一样" = "AL一" + "一样").
    remaining_suffix = ""
    while len(numeral) > 1:
        next_char = text[end : end + 1]
        if numeral[-1] == "一" and next_char and next_char in _LEXICAL_CONTINUATIONS:
            remaining_suffix = numeral[-1] + remaining_suffix
            numeral = numeral[:-1]
            end -= 1
            continue
        break

    next_char = text[end : end + 1]
    # A lone numeral char directly before a common Chinese word is almost
    # always part of that word ("coding一个游戏", "API一些接口"), not a number.
    if (
        len(numeral) == 1
        and numeral in _DIGIT_VALUES
        and next_char
        and next_char in _LEXICAL_CONTINUATIONS
    ):
        return original

    arabic = chinese_numeral_to_arabic(numeral)
    if arabic is None:
        return original

    compact = (
        len(latin) == 1
        or latin.isupper()
        or any(ch.isdigit() for ch in latin)
    )
    separator = "" if compact else " "
    return latin + separator + arabic + remaining_suffix


def _normalize_cjk_spacing(text: str) -> str:
    # Collapse runs of horizontal whitespace to a single ASCII space.
    text = re.sub(r"[ \t\u3000]+", " ", text)
    chars = list(text)
    result: list[str] = []
    index = 0
    length = len(chars)
    while index < length:
        ch = chars[index]
        if ch == " ":
            previous = result[-1] if result else ""
            following = chars[index + 1] if index + 1 < length else ""
            if previous and following:
                if _is_cjk_punct(previous) or _is_cjk_punct(following):
                    index += 1
                    continue
                if is_han_char(previous) and is_han_char(following):
                    index += 1
                    continue
            if not result or index + 1 >= length:
                index += 1
                continue
            # Collapse any remaining adjacent space.
            if result and result[-1] == " ":
                index += 1
                continue
            result.append(" ")
            index += 1
            continue
        result.append(ch)
        index += 1
    return "".join(result).strip()


def normalize_transcript_text(text: str) -> str:
    """Apply UAT transcript cleanups: CJK spacing and attached numerals."""
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    if not text:
        return ""
    converted = _LATIN_NUMERAL_RE.sub(_latin_numeral_substitute, text)
    return _normalize_cjk_spacing(converted)


def prepare_alignment_text(text: str) -> tuple[str, tuple[int | None, ...]]:
    """Add protective spaces around punctuation next to ASCII letters/digits.

    The Qwen forced aligner tokenizer merges Latin words across punctuation
    when there is no whitespace (e.g. raw ``Terminal，Linux`` becomes one unit
    ``TerminalLinux``). Inserting spaces next to ASCII alphanumerics makes the
    aligner emit separate units for the words on each side, so later cue
    splitting at punctuation can use real alignment timing.

    Returns ``(align_text, source_index_map)`` where ``source_index_map[i]`` is
    the character index in ``text`` for ``align_text[i]`` or ``None`` for an
    inserted space. Protected spans (3.14, 1,000, 12:30, Mr., ...) are never
    modified.
    """
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    if not text:
        return "", ()
    length = len(text)
    protected = [False] * length
    for span in find_protected_spans(text):
        for position in range(span.start, min(span.end, length)):
            protected[position] = True
    chars: list[str] = []
    mapping: list[int | None] = []
    position = 0
    while position < length:
        ch = text[position]
        if ch in _ALIGN_SPACING_PUNCT and not protected[position]:
            end = position + 1
            while (
                end < length
                and text[end] in _ALIGN_SPACING_PUNCT
                and not protected[end]
            ):
                end += 1
            previous = text[position - 1] if position > 0 else ""
            following = text[end] if end < length else ""
            if previous.isascii() and previous.isalnum():
                chars.append(" ")
                mapping.append(None)
            for index in range(position, end):
                chars.append(text[index])
                mapping.append(index)
            if following.isascii() and following.isalnum():
                chars.append(" ")
                mapping.append(None)
            position = end
            continue
        chars.append(ch)
        mapping.append(position)
        position += 1
    return "".join(chars), tuple(mapping)


def remap_alignment_span(
    source_map: Sequence[int | None],
    start: int,
    end: int,
) -> tuple[int, int] | None:
    """Map an ``[start, end)`` span in aligned text back to source indices."""
    if start < 0 or end < start or end > len(source_map):
        raise ValueError("对齐文本区间超出范围")
    mapped = [
        source_map[index]
        for index in range(start, end)
        if source_map[index] is not None
    ]
    if not mapped:
        return None
    return int(mapped[0]), int(mapped[-1]) + 1


__all__ = [
    "chinese_numeral_to_arabic",
    "is_han_char",
    "normalize_transcript_text",
    "prepare_alignment_text",
    "remap_alignment_span",
]
