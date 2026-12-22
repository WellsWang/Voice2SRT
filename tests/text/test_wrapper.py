from __future__ import annotations

import pytest

from voice2srt.config import LayoutConfig
from voice2srt.text.tokens import find_protected_spans
from voice2srt.text.wrapper import (
    LINE_END_FORBIDDEN,
    LINE_START_FORBIDDEN,
    display_width,
    line_width_limit,
    wrap_text,
)

pytestmark = pytest.mark.unit


def test_display_width_and_line_limits():
    assert display_width("你好") == 4
    assert display_width("abc") == 3
    assert display_width("你a好") == 5
    assert display_width("，。") == 4
    assert display_width("e\u0301") == 1  # combining mark has zero width
    assert display_width("") == 0
    config = LayoutConfig()
    assert line_width_limit("Hello world", config) == 42
    assert line_width_limit("你好 world", config) == 32  # 16 fullwidth * 2
    assert line_width_limit("你好", LayoutConfig(cjk_line_width=5, latin_line_width=10)) == 10
    assert line_width_limit("abc", LayoutConfig(cjk_line_width=5, latin_line_width=10)) == 10


def test_wrap_single_line_trimmed_and_invalid_inputs():
    result = wrap_text("  你好世界  ")
    assert result.fits is True
    assert result.lines == ("你好世界",)
    assert result.line_spans == ((2, 6),)
    assert wrap_text("") .fits is False
    assert wrap_text("   ").fits is False
    with pytest.raises(ValueError, match="不含换行"):
        wrap_text("a\nb")
    with pytest.raises(TypeError):
        wrap_text(None)  # type: ignore[arg-type]


def test_wrap_chinese_balanced_two_lines():
    config = LayoutConfig(cjk_line_width=6, latin_line_width=12)  # 12 cells per wide line
    result = wrap_text("一二三四五六七八", config)
    assert result.fits is True
    assert result.lines == ("一二三四", "五六七八")
    assert all(display_width(line) <= 12 for line in result.lines)
    # Every character is preserved in order.
    assert "".join(result.lines) == "一二三四五六七八"
    # Line spans map back to the input exactly.
    assert [ "一二三四五六七八"[a:b] for a, b in result.line_spans ] == list(result.lines)

    # Too long for two lines -> fits False, no compressed/truncated lines.
    too_long = "一二三四五六七八九十十一十二十三十四"
    assert wrap_text(too_long, config).fits is False
    assert wrap_text(too_long, config).lines == ()
    # But fits when max_lines allows a third line.
    three = wrap_text(too_long, LayoutConfig(cjk_line_width=6, latin_line_width=12, max_lines=3))
    assert three.fits is True
    assert len(three.lines) >= 2
    assert "".join(three.lines) == too_long
    assert all(display_width(line) <= 12 for line in three.lines)


def test_wrap_prefers_break_after_punctuation_and_balances_english_spaces():
    config = LayoutConfig(cjk_line_width=6, latin_line_width=12)
    result = wrap_text("一二三，四五六七", config)
    assert result.fits is True
    assert result.lines == ("一二三，", "四五六七")

    english = wrap_text("Hello world foo", LayoutConfig(latin_line_width=12))
    assert english.fits is True
    assert english.lines == ("Hello", "world foo")
    assert all(display_width(line) <= 12 for line in english.lines)

    # Multiple spaces collapse only at the wrap boundary (trimmed).
    spaced = wrap_text("Hello    world", LayoutConfig(latin_line_width=8))
    assert spaced.fits is True
    assert spaced.lines == ("Hello", "world")


def test_wrap_never_splits_protected_tokens_or_words():
    config = LayoutConfig(cjk_line_width=10, latin_line_width=10)
    text = "数值3.14和12:30与1,000及v1.2.3"
    protected = find_protected_spans(text)
    result = wrap_text(text, config)
    assert result.fits is True
    assert "".join(result.lines) == text
    # No line break falls strictly inside any protected span.
    boundary_positions = [end for _start, end in result.line_spans[:-1]]
    # Use actual text offsets of line spans to locate breaks.
    for (_s1, e1), (s2, _e2) in zip(result.line_spans, result.line_spans[1:]):
        # Break lies between e1 and s2; no protected span strictly crosses that gap.
        for span in protected:
            assert not (span.start < e1 < span.end and span.end > s2)
    assert all(not (span.start < e1 < span.end) for span in protected for e1 in boundary_positions)
    for span in protected:
        assert any(span.text in line for line in result.lines)

    # Long English word > limit cannot be broken -> fits False.
    long_word = "a" * 50
    assert wrap_text(long_word, LayoutConfig(latin_line_width=20)).fits is False
    # Word with space can split at the space.
    result2 = wrap_text("abcdefghij klmno", LayoutConfig(latin_line_width=12))
    assert result2.fits is True
    assert result2.lines == ("abcdefghij", "klmno")


def test_wrap_forbidden_line_start_and_end_punctuation():
    config = LayoutConfig(cjk_line_width=8, latin_line_width=16)  # 16 cells per wide line
    # A naive break before the comma would make the next line start with "，".
    text = "一二三四五六，七八九十十一十"
    result = wrap_text(text, config)
    assert result.fits is True
    assert "".join(result.lines) == text
    for line in result.lines:
        assert line[0] not in LINE_START_FORBIDDEN
        assert line[-1] not in LINE_END_FORBIDDEN
        assert display_width(line) <= 16
    assert any("，" in line for line in result.lines)

    # Opening bracket must never end a line.
    text2 = "一二三四五六七八（内容）"
    result2 = wrap_text(text2, config, protected_spans=())
    assert result2.fits is True
    assert "".join(result2.lines) == text2
    for line in result2.lines:
        assert line[0] not in LINE_START_FORBIDDEN
        assert line[-1] not in LINE_END_FORBIDDEN


def test_wrap_max_lines_one_and_default_widths():
    assert wrap_text("你好世界", LayoutConfig(max_lines=1)).fits is True
    too_wide = "一" * 17  # 34 cells > 32 default CJK width
    assert wrap_text(too_wide, LayoutConfig(max_lines=1)).fits is False
    # Default two lines support up to 32 CJK chars.
    assert wrap_text("一" * 32, LayoutConfig()).fits is True
    assert wrap_text("一" * 33, LayoutConfig()).fits is False
    # Default Latin line supports 42 chars and wraps at spaces if needed.
    assert wrap_text("a" * 42, LayoutConfig()).fits is True
    assert wrap_text("a" * 43, LayoutConfig()).fits is False
    sentence = "word " * 12
    result = wrap_text(sentence.strip(), LayoutConfig())
    assert result.fits is True
    assert all(display_width(line) <= 42 for line in result.lines)
    assert " ".join(result.lines) == sentence.strip()
