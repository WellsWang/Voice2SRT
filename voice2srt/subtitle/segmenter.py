"""Cue segmentation from punctuation/pause structure (design 10.1, 10.2).

Sentences are split at SENTENCE pause categories or preserved terminal
punctuation; sentences are never merged across those boundaries. Long
sentences are split (clause boundary -> largest internal gap -> balanced word
boundary) until every cue fits both the max-duration limit and the at-most-N
line/width limits from :mod:`voice2srt.text.wrapper`. Cue times are exactly
the first and last aligned unit samples; no time is averaged or invented.

Segmentation and line breaks are computed on canonical punctuation (including
rebuilt comma/period) and only then is comma/period filtering applied, so
toggling “保留逗号、句号” never changes cue count or cue timing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from voice2srt.config import SAMPLE_RATE, LayoutConfig
from voice2srt.subtitle.pauses import PauseCategory
from voice2srt.subtitle.srt import (
    SrtCue,
    SrtValidationError,
    fit_cue_durations,
    samples_to_ms,
)
from voice2srt.text.punctuation import (
    PunctuatedTranscript,
    RenderedToken,
    split_word_token,
)
from voice2srt.text.tokens import PunctuationKind, TokenKind, contains_han
from voice2srt.text.wrapper import WrapResult, display_width, wrap_text

logger = logging.getLogger(__name__)

_PAUSE_PUNCT_KINDS = frozenset(
    {
        PunctuationKind.COMMA,
        PunctuationKind.PERIOD,
        PunctuationKind.TERMINAL,
        PunctuationKind.ELLIPSIS,
    }
)
_PAUSE_OTHER_CHARS = frozenset("、；;：:")


def _has_pause_punctuation(tokens: tuple[RenderedToken, ...]) -> bool:
    """True when tokens contain punctuation that marks a spoken pause."""
    for token in tokens:
        if token.kind is not TokenKind.PUNCT:
            continue
        if token.punct_kind in _PAUSE_PUNCT_KINDS:
            return True
        if token.punct_kind is PunctuationKind.OTHER and token.text in _PAUSE_OTHER_CHARS:
            return True
    return False


@dataclass(frozen=True)
class CueSpan:
    """One final cue with sample-accurate timing and wrapped visible lines."""

    start_sample: int
    end_sample: int
    start_word_index: int
    end_word_index: int
    lines: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(frozen=True)
class SegmentationResult:
    spans: tuple[CueSpan, ...]
    cues: tuple[SrtCue, ...]
    reading_speed_warnings: tuple[str, ...] = ()


def _split_boundary_tokens(
    tokens: tuple[RenderedToken, ...],
) -> tuple[tuple[RenderedToken, ...], tuple[RenderedToken, ...]]:
    """Split boundary tokens into left (previous cue) and right (next cue).

    Trailing opening quotes/brackets belong to the next word; separator spaces
    at a cue boundary are dropped. Everything else (terminal punctuation,
    closing quotes, etc.) stays with the previous cue.
    """
    items = list(tokens)
    index = len(items)
    while index > 0 and items[index - 1].kind is TokenKind.SPACE:
        index -= 1
    right_reversed: list[RenderedToken] = []
    while index > 0:
        token = items[index - 1]
        if token.kind is TokenKind.PUNCT and token.punct_kind is PunctuationKind.OPEN_QUOTE:
            right_reversed.append(token)
            index -= 1
            while index > 0 and items[index - 1].kind is TokenKind.SPACE:
                index -= 1
            continue
        break
    right = list(reversed(right_reversed))
    left = items[:index]
    while left and left[0].kind is TokenKind.SPACE:
        left.pop(0)
    while left and left[-1].kind is TokenKind.SPACE:
        left.pop()
    return tuple(left), tuple(right)


def _visible_line_from_tokens(
    tokens: tuple[RenderedToken, ...],
    span: tuple[int, int],
    keep_comma_period: bool,
) -> str:
    start, end = span
    parts: list[str] = []
    position = 0
    for token in tokens:
        token_start = position
        token_end = position + len(token.text)
        position = token_end
        if token_end <= start or token_start >= end:
            continue
        if not token.visible_when(keep_comma_period):
            continue
        overlap_start = max(token_start, start)
        overlap_end = min(token_end, end)
        if overlap_end <= overlap_start:
            continue
        parts.append(token.text[overlap_start - token_start : overlap_end - token_start])
    return "".join(parts).strip()


def _reading_units(text: str) -> int:
    count = 0
    for ch in text:
        if ch.isspace():
            continue
        if ch.isalnum():
            count += 1
    return count


def segment_cues(
    transcript: PunctuatedTranscript,
    layout: LayoutConfig | None = None,
    *,
    total_samples: int | None = None,
) -> SegmentationResult:
    """Build final SRT cues from a punctuated transcript."""
    if not isinstance(transcript, PunctuatedTranscript):
        raise TypeError("transcript 必须是 PunctuatedTranscript")
    cfg = layout if layout is not None else LayoutConfig()
    words = transcript.word_tokens
    count = len(words)
    if count == 0:
        return SegmentationResult(spans=(), cues=())
    if len(transcript.boundaries) != count:
        raise ValueError("标点转写结果的边界数与词元数不匹配")
    for index, word in enumerate(words):
        if word.kind is not TokenKind.WORD or word.start_sample is None or word.end_sample is None:
            raise ValueError(f"第 {index} 个词元缺少时间信息")
        if word.end_sample < word.start_sample:
            raise ValueError(f"第 {index} 个词元结束时间早于开始时间")
        if index > 0 and words[index - 1].end_sample > word.start_sample:
            raise ValueError(f"第 {index} 个词元与前一个词元时间重叠")

    boundaries = transcript.boundaries
    split_tokens = [
        _split_boundary_tokens(boundaries[index].tokens) for index in range(count - 1)
    ]
    wrap_cache: dict[tuple[int, int], WrapResult] = {}
    text_cache: dict[tuple[int, int], str] = {}
    tokens_cache: dict[tuple[int, int], tuple[RenderedToken, ...]] = {}

    def cue_tokens(a: int, b: int) -> tuple[RenderedToken, ...]:
        key = (a, b)
        cached = tokens_cache.get(key)
        if cached is not None:
            return cached
        tokens: list[RenderedToken] = []
        if a == 0:
            tokens.extend(transcript.prefix_tokens)
        else:
            tokens.extend(split_tokens[a - 1][1])
        for index in range(a, b + 1):
            tokens.extend(split_word_token(words[index], transcript.protected_spans))
            if index < b:
                tokens.extend(boundaries[index].tokens)
            elif index == count - 1:
                tokens.extend(boundaries[index].tokens)  # suffix
            else:
                tokens.extend(split_tokens[index][0])
        result = tuple(tokens)
        tokens_cache[key] = result
        return result

    def cue_canonical_text(a: int, b: int) -> str:
        key = (a, b)
        cached = text_cache.get(key)
        if cached is None:
            cached = "".join(token.text for token in cue_tokens(a, b))
            text_cache[key] = cached
        return cached

    def cue_wrap(a: int, b: int) -> WrapResult:
        key = (a, b)
        cached = wrap_cache.get(key)
        if cached is None:
            cached = wrap_text(cue_canonical_text(a, b), cfg)
            wrap_cache[key] = cached
        return cached

    max_cue_samples = max(1, int(round(cfg.max_cue_duration_s * SAMPLE_RATE)))

    def duration_samples(a: int, b: int) -> int:
        return words[b].end_sample - words[a].start_sample

    def cue_fits(a: int, b: int) -> bool:
        if duration_samples(a, b) > max_cue_samples:
            return False
        # Single-line mode (default): each SRT cue is one line; line width does
        # not force wrapping or extra cue splits. Legacy multi-line wrapping is
        # still available with layout.single_line = false.
        if cfg.single_line:
            return True
        return cue_wrap(a, b).fits

    def balance_key(a: int, b: int, k: int) -> tuple[int, int, int]:
        left_width = display_width(cue_canonical_text(a, k).strip())
        right_width = display_width(cue_canonical_text(k + 1, b).strip())
        left_duration = words[k].end_sample - words[a].start_sample
        right_duration = words[b].end_sample - words[k + 1].start_sample
        return (
            abs(left_width - right_width),
            abs(left_duration - right_duration),
            k,
        )

    # Split into base segments first. With the punctuation strategy enabled,
    # every pause-marking punctuation token (comma, dunhao, period, question/
    # exclamation, semicolon, colon, ellipsis) ends a base cue so each clause
    # becomes its own subtitle. Otherwise only sentence boundaries split.
    base_segments: list[tuple[int, int]] = []
    segment_start = 0
    for index in range(count - 1):
        if cfg.split_on_punctuation:
            boundary_breaks = _has_pause_punctuation(split_tokens[index][0])
        else:
            boundary_breaks = False
        if boundary_breaks or boundaries[index].sentence_break:
            base_segments.append((segment_start, index))
            segment_start = index + 1
    base_segments.append((segment_start, count - 1))

    def split_sentence(a: int, b: int) -> list[tuple[int, int]]:
        if cue_fits(a, b):
            return [(a, b)]
        if a == b:
            # A single word cannot be split further without splitting a word
            # or inventing timing; emit it as one cue using its exact time.
            return [(a, b)]
        clause_candidates = [
            k
            for k in range(a, b)
            if boundaries[k].clause_break and not boundaries[k].sentence_break
        ]
        if clause_candidates:
            both_fit = [
                k
                for k in clause_candidates
                if cue_fits(a, k) and cue_fits(k + 1, b)
            ]
            pool = both_fit if both_fit else clause_candidates
            split_at = min(pool, key=lambda k: balance_key(a, b, k))
        else:
            gaps = [
                max(0, words[k + 1].start_sample - words[k].end_sample)
                for k in range(a, b)
            ]
            max_gap = max(gaps)
            if max_gap > 0:
                gap_candidates = [k for k in range(a, b) if gaps[k - a] == max_gap]
                split_at = min(gap_candidates, key=lambda k: balance_key(a, b, k))
            else:
                split_at = min(range(a, b), key=lambda k: balance_key(a, b, k))
        return split_sentence(a, split_at) + split_sentence(split_at + 1, b)

    cue_ranges: list[tuple[int, int]] = []
    for sentence_start, sentence_end in base_segments:
        cue_ranges.extend(split_sentence(sentence_start, sentence_end))

    spans: list[CueSpan] = []
    warnings: list[str] = []
    for cue_index, (a, b) in enumerate(cue_ranges, start=1):
        tokens = cue_tokens(a, b)
        canonical_text = cue_canonical_text(a, b)
        if cfg.single_line:
            visible_text = _visible_line_from_tokens(
                tokens, (0, len(canonical_text)), transcript.keep_comma_period
            )
            visible_lines = [visible_text] if visible_text else []
        else:
            wrap = cue_wrap(a, b)
            if wrap.fits:
                line_spans = wrap.line_spans
            else:
                start = 0
                end = len(canonical_text)
                while start < end and canonical_text[start].isspace():
                    start += 1
                while end > start and canonical_text[end - 1].isspace():
                    end -= 1
                line_spans = ((start, end),)
            visible_lines = [
                line
                for line in (
                    _visible_line_from_tokens(
                        tokens, span, transcript.keep_comma_period
                    )
                    for span in line_spans
                )
                if line
            ]
        if not visible_lines:
            visible_text = "".join(
                token.text
                for token in tokens
                if token.visible_when(transcript.keep_comma_period)
            ).strip()
            if visible_text:
                visible_lines = [visible_text]
        if not visible_lines:
            raise SrtValidationError(f"第 {cue_index} 条字幕文本为空")
        start_sample = words[a].start_sample
        end_sample = words[b].end_sample
        span_obj = CueSpan(
            start_sample=start_sample,
            end_sample=end_sample,
            start_word_index=a,
            end_word_index=b,
            lines=tuple(visible_lines),
        )
        spans.append(span_obj)

        cue_text = "".join(visible_lines)
        duration_s = (end_sample - start_sample) / SAMPLE_RATE
        if duration_s > 0:
            units = _reading_units(cue_text)
            threshold = cfg.cjk_cps_warn if contains_han(cue_text) else cfg.latin_cps_warn
            rate = units / duration_s
            if rate > threshold:
                warning = (
                    f"第 {cue_index} 条字幕阅读速度 {rate:.1f} 字/秒，超过建议阈值 {threshold:.1f}"
                )
                warnings.append(warning)
                logger.warning(warning)

    if total_samples is None:
        total = max(span.end_sample for span in spans)
        if total <= 0:
            total = 1
    else:
        if isinstance(total_samples, bool) or not isinstance(total_samples, int):
            raise TypeError("total_samples 必须是整数")
        if total_samples <= 0:
            raise ValueError("total_samples 必须为正")
        total = total_samples
    total_ms = max(1, samples_to_ms(total))

    raw_cues: list[SrtCue] = []
    for span in spans:
        start_ms = min(max(0, samples_to_ms(span.start_sample)), total_ms)
        end_ms = min(max(0, samples_to_ms(span.end_sample)), total_ms)
        if end_ms < start_ms:
            end_ms = start_ms
        raw_cues.append(SrtCue(start_ms, end_ms, span.lines))
    cues = fit_cue_durations(raw_cues, total_ms)
    return SegmentationResult(
        spans=tuple(spans),
        cues=cues,
        reading_speed_warnings=tuple(warnings),
    )


__all__ = ["CueSpan", "SegmentationResult", "segment_cues"]
