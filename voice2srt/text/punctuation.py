"""Punctuation rebuilding and comma/period filtering (design 9.2-9.5).

The canonical transcript keeps rebuilt sentence/clause periods and commas
(``keep_comma_period=True`` view). When the user disables “保留逗号、句号”,
only clause comma/period punctuation tokens are hidden; terminal punctuation
(？ ? ！ ! …), other punctuation (、；： quotes, brackets, ...) and protected
internal symbols (3.14, 1,000, 12:30, Mr., ASR-33) are never removed.

Segmentation decisions are made on the canonical transcript and then the
filter is applied to rendered lines, so toggling the punctuation option never
changes cue count or timing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from voice2srt.core.models import AlignedUnit
from voice2srt.subtitle.pauses import PauseAnalysis, PauseCategory
from voice2srt.text.tokens import (
    ProtectedSpan,
    PunctuationKind,
    ScannedText,
    TextToken,
    TokenKind,
    classify_punctuation_char,
    contains_han,
)


def _is_kept_char(ch: str) -> bool:
    return ch.isalnum() or ch == "'"

_CLAUSE_MARKER_CHARS = frozenset("；;：:、")


@dataclass(frozen=True)
class RenderedToken:
    """A token in the rebuilt transcript (canonical punctuation included)."""

    kind: TokenKind
    text: str
    punct_kind: PunctuationKind | None = None
    protected: bool = False
    unit_index: int | None = None
    start_sample: int | None = None
    end_sample: int | None = None
    auxiliary: bool = False
    char_start: int | None = None
    char_end: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TokenKind):
            raise TypeError("RenderedToken.kind 必须是 TokenKind")
        if not isinstance(self.text, str):
            raise TypeError("RenderedToken.text 必须是字符串")
        if self.kind is TokenKind.PUNCT and self.punct_kind is None:
            raise ValueError("标点 token 必须设置 punct_kind")
        if self.kind is not TokenKind.PUNCT and self.punct_kind is not None:
            raise ValueError("非标点 token 不能设置 punct_kind")

    @property
    def is_word(self) -> bool:
        return self.kind is TokenKind.WORD

    @property
    def is_space(self) -> bool:
        return self.kind is TokenKind.SPACE

    @property
    def is_punct(self) -> bool:
        return self.kind is TokenKind.PUNCT

    @property
    def is_clause_punct(self) -> bool:
        return self.kind is TokenKind.PUNCT and self.punct_kind in (
            PunctuationKind.COMMA,
            PunctuationKind.PERIOD,
        )

    def visible_when(self, keep_comma_period: bool) -> bool:
        if keep_comma_period:
            return True
        if self.is_clause_punct:
            return False
        if self.kind is TokenKind.SPACE and self.auxiliary:
            return False
        return True


@dataclass(frozen=True)
class BoundaryRender:
    """Rendered punctuation/space tokens between two words (or suffix)."""

    left_unit_index: int
    right_unit_index: int | None
    category: PauseCategory | None
    style_language: str  # "zh" | "en"
    tokens: tuple[RenderedToken, ...]
    sentence_break: bool = False
    clause_break: bool = False

    @property
    def text(self) -> str:
        return "".join(token.text for token in self.tokens)

    def visible_text(self, keep_comma_period: bool) -> str:
        return "".join(
            token.text for token in self.tokens if token.visible_when(keep_comma_period)
        )


@dataclass(frozen=True)
class PunctuatedTranscript:
    """Canonical punctuated transcript plus punctuation visibility setting."""

    prefix_tokens: tuple[RenderedToken, ...]
    word_tokens: tuple[RenderedToken, ...]
    boundaries: tuple[BoundaryRender, ...]
    units: tuple[AlignedUnit, ...]
    keep_comma_period: bool
    protected_spans: tuple[ProtectedSpan, ...] = ()

    @property
    def tokens(self) -> tuple[RenderedToken, ...]:
        result: list[RenderedToken] = list(self.prefix_tokens)
        count = len(self.word_tokens)
        for index in range(count):
            result.extend(split_word_token(self.word_tokens[index], self.protected_spans))
            if index < len(self.boundaries):
                result.extend(self.boundaries[index].tokens)
        return tuple(result)

    @property
    def canonical_text(self) -> str:
        return "".join(token.text for token in self.tokens)

    @property
    def text(self) -> str:
        return "".join(
            token.text
            for token in self.tokens
            if token.visible_when(self.keep_comma_period)
        )


def _render_token(token: TextToken) -> RenderedToken:
    return RenderedToken(
        kind=token.kind,
        text=token.text,
        punct_kind=token.punct_kind,
        protected=token.protected,
        unit_index=token.unit_index,
        start_sample=token.start_sample,
        end_sample=token.end_sample,
        char_start=token.char_start,
        char_end=token.char_end,
    )


def split_word_token(
    token: RenderedToken,
    protected_spans: Sequence[ProtectedSpan],
) -> tuple[RenderedToken, ...]:
    """Split a raw unit slice at internal punctuation while keeping its timing.

    Qwen's aligner tokenizer can merge latin words across punctuation (e.g.
    ``devptySSH`` spanning raw ``devpty，SSH``). The aligned unit stays one
    timing unit for segmentation/pause boundaries, but its display tokens are
    split so clause comma/period tokens inside the raw slice are filtered by
    ``keep_comma_period`` and line wrapping can break at them. Protected
    internal symbols (``3.14``, ``ASR-33``, ``Mr.``) are kept whole.
    """
    text = token.text
    if not text or token.char_start is None:
        return (token,)
    base_start = int(token.char_start)
    base_end = base_start + len(text)
    overlapping = [
        span for span in protected_spans if span.end > base_start and span.start < base_end
    ]
    # Fast path: no protected overlap and no unprotected internal punctuation.
    if not overlapping and all(_is_kept_char(ch) for ch in text):
        return (token,)

    pieces: list[RenderedToken] = []
    buffer: list[str] = []
    buffer_start = 0

    def flush(end_position: int) -> None:
        if not buffer:
            return
        piece_text = "".join(buffer)
        pieces.append(
            RenderedToken(
                kind=token.kind,
                text=piece_text,
                protected=token.protected,
                unit_index=token.unit_index,
                start_sample=token.start_sample,
                end_sample=token.end_sample,
                char_start=buffer_start,
                char_end=end_position,
            )
        )
        buffer.clear()

    position = 0
    length = len(text)
    while position < length:
        global_position = base_start + position
        span = next(
            (item for item in overlapping if item.start <= global_position < item.end),
            None,
        )
        if span is not None:
            flush(global_position)
            end_global = min(span.end, base_end)
            piece_text = text[position : end_global - base_start]
            pieces.append(
                RenderedToken(
                    kind=TokenKind.WORD,
                    text=piece_text,
                    protected=True,
                    unit_index=token.unit_index,
                    start_sample=token.start_sample,
                    end_sample=token.end_sample,
                    char_start=global_position,
                    char_end=end_global,
                )
            )
            position = end_global - base_start
            continue
        ch = text[position]
        if ch == "." and text.startswith("...", position):
            flush(global_position)
            end = position
            while end < length and text[end] == ".":
                end += 1
            pieces.append(
                RenderedToken(
                    kind=TokenKind.PUNCT,
                    text=text[position:end],
                    punct_kind=PunctuationKind.ELLIPSIS,
                    char_start=global_position,
                    char_end=base_start + end,
                )
            )
            position = end
            continue
        if ch in "…⋯":
            flush(global_position)
            end = position
            while end < length and text[end] in "…⋯":
                end += 1
            pieces.append(
                RenderedToken(
                    kind=TokenKind.PUNCT,
                    text=text[position:end],
                    punct_kind=PunctuationKind.ELLIPSIS,
                    char_start=global_position,
                    char_end=base_start + end,
                )
            )
            position = end
            continue
        if not _is_kept_char(ch):
            flush(global_position)
            previous_char = text[position - 1] if position > 0 else ""
            punct_kind = classify_punctuation_char(ch, previous_char=previous_char)
            pieces.append(
                RenderedToken(
                    kind=TokenKind.PUNCT,
                    text=ch,
                    punct_kind=punct_kind,
                    char_start=global_position,
                    char_end=global_position + 1,
                )
            )
            position += 1
            continue
        if not buffer:
            buffer_start = global_position
        buffer.append(ch)
        position += 1
    flush(base_start + position)
    if len(pieces) == 1 and pieces[0].kind == token.kind and pieces[0].text == token.text:
        return (token,)
    return tuple(pieces)


def _collapse_spaces(tokens: Sequence[RenderedToken]) -> list[RenderedToken]:
    result: list[RenderedToken] = []
    for token in tokens:
        if token.kind is TokenKind.SPACE:
            if result and result[-1].kind is TokenKind.SPACE:
                continue
            result.append(RenderedToken(kind=TokenKind.SPACE, text=" "))
        else:
            result.append(token)
    return result


def _strip_outer_spaces(tokens: Sequence[RenderedToken]) -> tuple[list[RenderedToken], bool]:
    items = list(tokens)
    leading = bool(items and items[0].kind is TokenKind.SPACE)
    trailing = bool(items and items[-1].kind is TokenKind.SPACE)
    while items and items[0].kind is TokenKind.SPACE:
        items.pop(0)
    while items and items[-1].kind is TokenKind.SPACE:
        items.pop()
    return items, leading or trailing


def _contains_terminal(tokens: Sequence[RenderedToken]) -> bool:
    return any(
        token.kind is TokenKind.PUNCT
        and token.punct_kind in (PunctuationKind.TERMINAL, PunctuationKind.ELLIPSIS)
        for token in tokens
    )


def _contains_other_clause_marker(tokens: Sequence[RenderedToken]) -> bool:
    return any(
        token.kind is TokenKind.PUNCT
        and token.punct_kind is PunctuationKind.OTHER
        and token.text in _CLAUSE_MARKER_CHARS
        for token in tokens
    )


def _contains_semantic_other(tokens: Sequence[RenderedToken]) -> bool:
    return any(
        token.kind is TokenKind.PUNCT
        and token.punct_kind
        in (PunctuationKind.TERMINAL, PunctuationKind.ELLIPSIS, PunctuationKind.OTHER)
        for token in tokens
    )


def _punctuation_token(kind: PunctuationKind, text: str) -> RenderedToken:
    return RenderedToken(kind=TokenKind.PUNCT, text=text, punct_kind=kind)


def _insert_punctuation(
    preserved: Sequence[RenderedToken],
    *,
    style: str,
    punctuation_kind: PunctuationKind,
    punctuation_text: str,
    has_next_word: bool,
) -> list[RenderedToken]:
    spaced = _collapse_spaces(preserved)
    if style == "zh":
        core, _had_space = _strip_outer_spaces(spaced)
        insert_at = len(core)
        for index, token in enumerate(core):
            if token.kind is TokenKind.PUNCT and token.punct_kind is PunctuationKind.CLOSE_QUOTE:
                insert_at = index
                break
        result: list[RenderedToken] = []
        inserted = False
        for index, token in enumerate(core):
            if index == insert_at and not inserted:
                result.append(_punctuation_token(punctuation_kind, punctuation_text))
                inserted = True
            result.append(token)
        if not inserted:
            result.append(_punctuation_token(punctuation_kind, punctuation_text))
        # Chinese punctuation sits directly against words/quotes: drop spaces
        # adjacent to the inserted comma/period.
        cleaned: list[RenderedToken] = []
        for index, token in enumerate(result):
            if token.kind is TokenKind.SPACE:
                prev_tok = result[index - 1] if index > 0 else None
                next_tok = result[index + 1] if index + 1 < len(result) else None
                if (
                    prev_tok is not None
                    and prev_tok.kind is TokenKind.PUNCT
                    and prev_tok.punct_kind in (PunctuationKind.COMMA, PunctuationKind.PERIOD)
                ) or (
                    next_tok is not None
                    and next_tok.kind is TokenKind.PUNCT
                    and next_tok.punct_kind in (PunctuationKind.COMMA, PunctuationKind.PERIOD)
                ):
                    continue
            cleaned.append(token)
        return cleaned

    # English: punctuation goes outside closing quotes, directly after the
    # previous word, followed by exactly one space before the next word.
    core, had_space = _strip_outer_spaces(spaced)
    result = list(core)
    result.append(_punctuation_token(punctuation_kind, punctuation_text))
    if has_next_word:
        result.append(
            RenderedToken(kind=TokenKind.SPACE, text=" ", auxiliary=not had_space)
        )
    return result


def _split_trailing_open_quotes(
    tokens: Sequence[RenderedToken],
) -> tuple[list[RenderedToken], list[RenderedToken]]:
    """Separate trailing opening quotes (belonging to the next word) from a cluster."""
    items = list(tokens)
    end = len(items)
    while end > 0 and items[end - 1].kind is TokenKind.SPACE:
        end -= 1
    right_reversed: list[RenderedToken] = []
    while end > 0:
        token = items[end - 1]
        if token.kind is TokenKind.PUNCT and token.punct_kind is PunctuationKind.OPEN_QUOTE:
            right_reversed.append(token)
            end -= 1
            continue
        if (
            token.kind is TokenKind.SPACE
            and end >= 2
            and items[end - 2].kind is TokenKind.PUNCT
            and items[end - 2].punct_kind is PunctuationKind.OPEN_QUOTE
        ):
            end -= 1
            continue
        break
    if not right_reversed:
        return items, []
    right = list(reversed(right_reversed))
    return items[:end], right


def _process_cluster(
    raw_tokens: Sequence[TextToken],
    *,
    category: PauseCategory | None,
    is_final: bool,
    style: str,
) -> tuple[list[RenderedToken], bool, bool]:
    """Return (rendered_tokens, sentence_break, clause_break)."""
    tokens = [_render_token(token) for token in raw_tokens]
    trailing_open_quotes: list[RenderedToken] = []
    if not is_final:
        tokens, trailing_open_quotes = _split_trailing_open_quotes(tokens)
    native_clause = [token for token in tokens if token.is_clause_punct]
    removed_any_clause = bool(native_clause)
    preserved: list[RenderedToken] = []
    for token in tokens:
        if not token.is_clause_punct:
            preserved.append(token)
    preserved = _collapse_spaces(preserved)

    sentence_period = "。" if style == "zh" else "."
    comma_text = "，" if style == "zh" else ","

    if is_final:
        should_add_period = removed_any_clause and not _contains_terminal(preserved)
        if should_add_period:
            preserved = _insert_punctuation(
                preserved,
                style=style,
                punctuation_kind=PunctuationKind.PERIOD,
                punctuation_text=sentence_period,
                has_next_word=False,
            )
        else:
            # Trailing whitespace is meaningless at the end of a cue/sentence.
            core, _ = _strip_outer_spaces(preserved)
            preserved = core
        # Suffix clips only clause commas/periods; keep other punctuation.
        return preserved, True, False

    assert category is not None

    # When the model already emitted a clause comma/period at a no-pause
    # boundary, preserve it instead of deleting it: UAT punctuation-driven cue
    # splitting relies on text punctuation, and deleting it after alignment
    # spacing can concatenate adjacent English words ("TTY,SSH" -> "TTYSSH").
    if category is PauseCategory.NONE and removed_any_clause:
        preserved = _collapse_spaces(tokens)
        sentence_break = any(
            token.punct_kind is PunctuationKind.PERIOD for token in native_clause
        ) or _contains_terminal(preserved)
        clause_break = any(
            token.punct_kind is PunctuationKind.COMMA for token in native_clause
        ) or _contains_other_clause_marker(preserved)
        if trailing_open_quotes:
            preserved = preserved + trailing_open_quotes
        return preserved, sentence_break, clause_break

    terminal_exists = _contains_terminal(preserved)
    sentence_break = category is PauseCategory.SENTENCE or terminal_exists
    clause_break = category is PauseCategory.CLAUSE or _contains_other_clause_marker(preserved)

    add_kind: PunctuationKind | None = None
    add_text = ""
    if category is PauseCategory.SENTENCE:
        if not terminal_exists:
            add_kind = PunctuationKind.PERIOD
            add_text = sentence_period
    elif category is PauseCategory.CLAUSE:
        if not _contains_semantic_other(preserved):
            add_kind = PunctuationKind.COMMA
            add_text = comma_text
    # NONE adds nothing; terminal/other punctuation was already preserved.

    if add_kind is not None:
        preserved = _insert_punctuation(
            preserved,
            style=style,
            punctuation_kind=add_kind,
            punctuation_text=add_text,
            has_next_word=True,
        )
    else:
        # No punctuation is added; keep the original token order, collapsing
        # whitespace runs to a single separator space.
        preserved = _collapse_spaces(preserved)
    if trailing_open_quotes:
        preserved = preserved + trailing_open_quotes
    return preserved, sentence_break, clause_break


def _context_style_for_boundary(
    boundary_index: int,
    *,
    word_texts: Sequence[str],
    hard_boundaries: Sequence[bool],
) -> str:
    count = len(word_texts)
    if count == 1:
        return "zh" if contains_han(word_texts[0]) else "en"
    if hard_boundaries[boundary_index]:
        previous = -1
        for j in range(boundary_index - 1, -1, -1):
            if hard_boundaries[j]:
                previous = j
                break
        start = previous + 1
        end = boundary_index
    else:
        previous = -1
        for j in range(boundary_index - 1, -1, -1):
            if hard_boundaries[j]:
                previous = j
                break
        next_hard: int | None = None
        for j in range(boundary_index + 1, count - 1):
            if hard_boundaries[j]:
                next_hard = j
                break
        start = previous + 1
        end = next_hard if next_hard is not None else count - 1
    text = "".join(word_texts[start : end + 1])
    return "zh" if contains_han(text) else "en"


def _context_style_for_suffix(
    *,
    word_texts: Sequence[str],
    hard_boundaries: Sequence[bool],
) -> str:
    count = len(word_texts)
    previous = -1
    for j in range(count - 2, -1, -1):
        if hard_boundaries[j]:
            previous = j
            break
    text = "".join(word_texts[previous + 1 : count])
    return "zh" if contains_han(text) else "en"


def rebuild_punctuation(
    scanned: ScannedText,
    pauses: PauseAnalysis,
    *,
    keep_comma_period: bool = True,
) -> PunctuatedTranscript:
    """Rebuild clause/sentence punctuation from pauses and filter by the option.

    The returned object stores canonical tokens (including rebuilt comma/period
    punctuation). ``.text`` applies ``keep_comma_period``, while segmenters use
    canonical tokens so cue grouping/timing is independent of the toggle.
    """
    if not isinstance(scanned, ScannedText):
        raise TypeError("scanned 必须是 ScannedText")
    if not isinstance(pauses, PauseAnalysis):
        raise TypeError("pauses 必须是 PauseAnalysis")
    unit_count = len(scanned.units)
    word_tokens = list(scanned.unit_tokens())
    if unit_count == 0:
        # No aligned words: keep scanned tokens as literal prefix, no boundaries.
        prefix = tuple(_render_token(token) for token in scanned.tokens)
        return PunctuatedTranscript(
            prefix_tokens=prefix,
            word_tokens=(),
            boundaries=(),
            units=(),
            keep_comma_period=bool(keep_comma_period),
        )
    if len(word_tokens) != unit_count:
        raise ValueError(
            f"扫描出的对齐词元数（{len(word_tokens)}）与对齐单元数（{unit_count}）不一致"
        )
    if len(pauses.boundaries) != max(0, unit_count - 1):
        raise ValueError(
            f"停顿分类边界数（{len(pauses.boundaries)}）与对齐单元数不匹配"
        )
    # Identify clusters between word tokens in the scanned token stream.
    token_list = list(scanned.tokens)
    word_positions: list[int] = []
    for target in word_tokens:
        for index, token in enumerate(token_list):
            if (
                token.kind is TokenKind.WORD
                and token.unit_index == target.unit_index
                and token.char_start == target.char_start
            ):
                word_positions.append(index)
                break
        else:
            raise ValueError(f"扫描结果中找不到对齐单元 {target.unit_index} 的词元")
    if word_positions != sorted(word_positions):
        raise ValueError("对齐词元在文本中的顺序与对齐单元顺序不一致")

    prefix_raw = token_list[: word_positions[0]]
    clusters_raw: list[list[TextToken]] = []
    for index in range(unit_count - 1):
        clusters_raw.append(token_list[word_positions[index] + 1 : word_positions[index + 1]])
    suffix_raw = token_list[word_positions[-1] + 1 :]

    word_rendered = tuple(_render_token(token) for token in word_tokens)
    word_texts = [token.text for token in word_rendered]
    categories = pauses.categories

    hard_boundaries: list[bool] = []
    for index in range(unit_count - 1):
        cluster_rendered = [_render_token(token) for token in clusters_raw[index]]
        hard_boundaries.append(
            categories[index] is PauseCategory.SENTENCE
            or _contains_terminal(cluster_rendered)
        )

    boundaries: list[BoundaryRender] = []
    for index in range(unit_count - 1):
        style = _context_style_for_boundary(
            index,
            word_texts=word_texts,
            hard_boundaries=hard_boundaries,
        )
        rendered, sentence_break, clause_break = _process_cluster(
            clusters_raw[index],
            category=categories[index],
            is_final=False,
            style=style,
        )
        boundaries.append(
            BoundaryRender(
                left_unit_index=index,
                right_unit_index=index + 1,
                category=categories[index],
                style_language=style,
                tokens=tuple(rendered),
                sentence_break=sentence_break,
                clause_break=clause_break,
            )
        )
    suffix_style = _context_style_for_suffix(
        word_texts=word_texts,
        hard_boundaries=hard_boundaries,
    )
    suffix_rendered, _, _ = _process_cluster(
        suffix_raw,
        category=None,
        is_final=True,
        style=suffix_style,
    )
    boundaries.append(
        BoundaryRender(
            left_unit_index=unit_count - 1,
            right_unit_index=None,
            category=None,
            style_language=suffix_style,
            tokens=tuple(suffix_rendered),
            sentence_break=True,
            clause_break=False,
        )
    )
    return PunctuatedTranscript(
        prefix_tokens=tuple(_render_token(token) for token in prefix_raw),
        word_tokens=word_rendered,
        boundaries=tuple(boundaries),
        units=scanned.units,
        keep_comma_period=bool(keep_comma_period),
        protected_spans=scanned.protected_spans,
    )


def filter_punctuation(
    tokens: Sequence[RenderedToken],
    *,
    keep_comma_period: bool,
) -> list[RenderedToken]:
    """Return only tokens visible under the comma/period retention setting."""
    return [token for token in tokens if token.visible_when(keep_comma_period)]


__all__ = [
    "BoundaryRender",
    "PunctuatedTranscript",
    "RenderedToken",
    "filter_punctuation",
    "rebuild_punctuation",
    "split_word_token",
]
