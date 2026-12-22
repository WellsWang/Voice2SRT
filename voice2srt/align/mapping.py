"""Text/token mapping helpers for forced alignment and recovery.

The Qwen3 forced aligner tokenizes text into CJK characters or Latin/other
words after removing punctuation and whitespace. These helpers map its output
tokens back to original character ranges and choose the alignment language for
Chinese/English/mixed text.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from voice2srt.core.errors import AlignmentError

# Canonical language names accepted by qwen-asr / Qwen3-ForcedAligner.
SUPPORTED_ALIGNMENT_LANGUAGES: tuple[str, ...] = (
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
)
_LANGUAGE_BY_LOWER = {name.lower(): name for name in SUPPORTED_ALIGNMENT_LANGUAGES}
_LANGUAGE_BY_LOWER["mandarin"] = "Chinese"
_LANGUAGE_BY_LOWER["中文"] = "Chinese"
_LANGUAGE_BY_LOWER["英语"] = "English"
_UNKNOWN_LANGUAGES = frozenset({"", "none", "unknown", "null"})
_SENTENCE_TERMINATORS = frozenset("。！？!?；;…")
_CLOSING_MARKS = frozenset("”’\"'）)】》」』]")
_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "no", "fig"}
)


def is_alignment_kept_char(ch: str) -> bool:
    """Mirror Qwen's tokenizer rule: letters, numbers and apostrophes are kept."""
    if not ch:
        return False
    if ch == "'":
        return True
    category = unicodedata.category(ch)
    return category.startswith("L") or category.startswith("N")


def normalize_alignment_text(text: str) -> str:
    """Drop punctuation/whitespace/symbols, keeping only alignable characters."""
    return "".join(ch for ch in text if is_alignment_kept_char(ch))


def has_alignable_text(text: str) -> bool:
    return any(is_alignment_kept_char(ch) for ch in text)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def _canonical_language(value: str) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    return _LANGUAGE_BY_LOWER.get(text.lower())


def choose_alignment_language(text: str, asr_language: str = "") -> str:
    """Pick the aligner language from transcript script and ASR language hint.

    Rules (design 8.2):
    - Text containing Han characters uses the Chinese path (unless the ASR
      language explicitly says Japanese or Korean).
    - Pure Latin text uses English unless the ASR hint names another supported
      non-Chinese language (e.g. French/German).
    - Otherwise reuse the first ASR language token when supported, defaulting
      to Chinese.
    """
    primary_raw = str(asr_language or "").split(",")[0].strip()
    primary = _canonical_language(primary_raw)
    lowered_primary = primary_raw.lower()
    has_han = any(_is_cjk_char(ch) for ch in text)
    if has_han:
        if primary in ("Japanese", "Korean"):
            return primary
        return "Chinese"
    has_latin = any(("a" <= ch.lower() <= "z") for ch in text)
    if has_latin:
        if primary is not None and primary != "Chinese":
            return primary
        return "English"
    if primary is not None:
        return primary
    if lowered_primary in _UNKNOWN_LANGUAGES or not primary_raw:
        return "Chinese"
    return "Chinese"


def map_tokens_to_char_ranges(text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
    """Map aligner output tokens sequentially back to ``text`` character ranges.

    Punctuation and whitespace in ``text`` are skipped. Each token's kept
    characters must match the next kept characters of the original text in
    order; otherwise :class:`AlignmentError` is raised. Uncovered trailing
    text is left for the alignment validator to report as a coverage failure.
    """
    kept: list[tuple[int, str]] = [
        (index, ch) for index, ch in enumerate(text) if is_alignment_kept_char(ch)
    ]
    cursor = 0
    ranges: list[tuple[int, int]] = []
    for token_index, token in enumerate(tokens):
        normalized = normalize_alignment_text(str(token))
        if not normalized:
            raise AlignmentError(f"对齐器返回了不含可对齐字符的词元（序号 {token_index}）")
        if cursor + len(normalized) > len(kept):
            raise AlignmentError(
                f"对齐词元超出原始文本长度（词元 {token_index}：{token!r}）"
            )
        slice_refs = kept[cursor : cursor + len(normalized)]
        for (_, raw_char), token_char in zip(slice_refs, normalized):
            if raw_char != token_char:
                raise AlignmentError(
                    f"对齐词元与原始文本不匹配（词元 {token_index}：{token!r}，"
                    f"期望字符 {raw_char!r}，实际 {token_char!r}）"
                )
        ranges.append((slice_refs[0][0], slice_refs[-1][0] + 1))
        cursor += len(normalized)
    return ranges


def split_sentences_with_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentence spans using native sentence punctuation.

    Spans keep original character offsets and include trailing terminal
    punctuation and closing quotes. Decimal points and common abbreviations
    are not treated as sentence endings. Spans without alignable characters
    are dropped.
    """
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(text)

    def emit(end: int) -> None:
        nonlocal start, index
        if end <= start:
            index = max(end, index)
            return
        span_text = text[start:end]
        if has_alignable_text(span_text):
            spans.append((start, end))
        start = end
        index = end

    while index < length:
        ch = text[index]
        if ch in _SENTENCE_TERMINATORS:
            end = index + 1
            while end < length and (text[end] in _SENTENCE_TERMINATORS or text[end] in _CLOSING_MARKS):
                end += 1
            emit(end)
            continue
        if ch == ".":
            next_ch = text[index + 1] if index + 1 < length else ""
            prev_ch = text[index - 1] if index > 0 else ""
            word_start = index - 1
            while word_start >= start and text[word_start].isalpha():
                word_start -= 1
            word = text[word_start + 1 : index].lower()
            is_abbrev = word in _ABBREVIATIONS
            is_decimal = prev_ch.isdigit() and next_ch.isdigit()
            is_sentence_end = (
                not is_decimal
                and not is_abbrev
                and (next_ch == "" or next_ch.isspace() or next_ch in _CLOSING_MARKS)
            )
            if is_sentence_end:
                end = index + 1
                while end < length and text[end] in _CLOSING_MARKS:
                    end += 1
                emit(end)
                continue
        index += 1
    if start < length:
        span_text = text[start:length]
        if has_alignable_text(span_text):
            spans.append((start, length))
    return spans


__all__ = [
    "SUPPORTED_ALIGNMENT_LANGUAGES",
    "choose_alignment_language",
    "has_alignable_text",
    "is_alignment_kept_char",
    "map_tokens_to_char_ranges",
    "normalize_alignment_text",
    "split_sentences_with_spans",
]
