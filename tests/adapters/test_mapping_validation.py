from __future__ import annotations

import pytest

from voice2srt.align.mapping import (
    choose_alignment_language,
    is_alignment_kept_char,
    map_tokens_to_char_ranges,
    normalize_alignment_text,
    split_sentences_with_spans,
)
from voice2srt.align.validation import (
    AlignmentReport,
    AlignmentValidationError,
    validate_alignment,
)
from voice2srt.core.errors import AlignmentError
from voice2srt.core.models import AlignedUnit

pytestmark = pytest.mark.unit


def unit(
    text: str,
    char_start: int,
    char_end: int,
    start: int,
    end: int,
    confidence: float | None = None,
) -> AlignedUnit:
    return AlignedUnit(
        text=text,
        char_start=char_start,
        char_end=char_end,
        start_sample=start,
        end_sample=end,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------


def test_kept_char_rules_and_normalization():
    assert is_alignment_kept_char("中")
    assert is_alignment_kept_char("A")
    assert is_alignment_kept_char("9")
    assert is_alignment_kept_char("'")
    assert not is_alignment_kept_char("，")
    assert not is_alignment_kept_char(" ")
    assert not is_alignment_kept_char("-")
    assert normalize_alignment_text("现在的 TTY，ASR-33！") == "现在的TTYASR33"


@pytest.mark.parametrize(
    ("text", "asr_language", "expected"),
    [
        ("今天天气不错", "", "Chinese"),
        ("Hello world", "", "English"),
        ("今天的TTY也是从Teletype留下来的", "Chinese,English", "Chinese"),
        ("Hello world", "Chinese", "English"),
        ("Hello world", "English", "English"),
        ("Bonjour le monde", "French", "French"),
        ("Bonjour le monde", "French,English", "French"),
        ("12345", "English", "English"),
        ("12345", "", "Chinese"),
        ("", "Chinese", "Chinese"),
        ("", "", "Chinese"),
        ("こんにちは", "Japanese", "Japanese"),
        ("안녕하세요", "Korean", "Korean"),
        ("漢字のテスト", "Japanese", "Japanese"),
        ("漢字のテスト", "Chinese", "Chinese"),
        ("测试", "unknown", "Chinese"),
        ("Hello", "unknown", "English"),
    ],
)
def test_choose_alignment_language(text, asr_language, expected):
    assert choose_alignment_language(text, asr_language) == expected


def test_map_tokens_to_char_ranges_skips_punctuation_and_spaces():
    text = "现在的TTY，这个缩写也是从Teletype留下来的。"
    tokens = ["现", "在", "的", "TTY", "这", "个", "缩", "写", "也", "是", "从", "Teletype", "留", "下", "来", "的"]
    ranges = map_tokens_to_char_ranges(text, tokens)
    assert len(ranges) == len(tokens)
    assert ranges[0] == (0, 1)
    assert ranges[3] == (3, 6)
    assert text[ranges[3][0] : ranges[3][1]] == "TTY"
    assert text[ranges[11][0] : ranges[11][1]] == "Teletype"
    assert ranges[-1] == (len(text) - 2, len(text) - 1)
    # Every token range matches its original characters.
    for token, (start, end) in zip(tokens, ranges):
        assert normalize_alignment_text(text[start:end]) == token


def test_map_tokens_to_char_ranges_handles_merged_latin_and_digits():
    text = "连接ASR-33和3.14。"
    ranges = map_tokens_to_char_ranges(text, ["连", "接", "ASR33", "和", "314"])
    assert text[ranges[2][0] : ranges[2][1]] == "ASR-33"
    assert text[ranges[4][0] : ranges[4][1]] == "3.14"


def test_map_tokens_to_char_ranges_errors():
    with pytest.raises(AlignmentError, match="不匹配"):
        map_tokens_to_char_ranges("你好", ["你", "坏"])
    with pytest.raises(AlignmentError, match="超出原始文本长度"):
        map_tokens_to_char_ranges("你好", ["你", "好", "呀"])
    with pytest.raises(AlignmentError, match="不含可对齐字符"):
        map_tokens_to_char_ranges("你好", ["，"])


def test_split_sentences_with_spans_chinese_english_and_decimals():
    chinese = "今天下雨。我们去公园！你呢？"
    spans = split_sentences_with_spans(chinese)
    assert [chinese[s:e] for s, e in spans] == ["今天下雨。", "我们去公园！", "你呢？"]
    assert spans[0] == (0, 5)

    english = "Hello world. This is 3.14 test! Done."
    spans = split_sentences_with_spans(english)
    assert [english[s:e] for s, e in spans] == ["Hello world.", " This is 3.14 test!", " Done."]

    abbrev = "Mr. Smith went home. He slept."
    spans = split_sentences_with_spans(abbrev)
    assert [abbrev[s:e] for s, e in spans] == ["Mr. Smith went home.", " He slept."]

    quoted = "他说：“今天下雨。”然后走了。"
    spans = split_sentences_with_spans(quoted)
    assert [quoted[s:e] for s, e in spans] == ["他说：“今天下雨。”", "然后走了。"]

    assert split_sentences_with_spans("") == []
    assert split_sentences_with_spans("，。！") == []
    assert split_sentences_with_spans("只有一句话") == [(0, 5)]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_alignment_accepts_coverage_zero_duration_and_punctuation():
    text = "你好，世界！"
    units = [
        unit("你", 0, 1, 0, 1000, 0.9),
        unit("好", 1, 2, 1000, 1000, 0.8),  # zero-duration unit is legal
        unit("世界", 3, 5, 2000, 4000),  # merged across the comma
    ]
    report = validate_alignment(units, text, 5000, chunk_index=2)
    assert report == AlignmentReport(unit_count=3, kept_chars=4, covered_kept_chars=4)
    # Empty / punctuation-only texts accept an empty result.
    assert validate_alignment([], "", 10) == AlignmentReport(0, 0, 0)
    assert validate_alignment([], "，。！", 10) == AlignmentReport(0, 0, 0)


def test_validate_alignment_rejects_time_problems():
    text = "你好世界"
    good = [
        unit("你", 0, 1, 0, 1000),
        unit("好", 1, 2, 1000, 2000),
        unit("世", 2, 3, 2000, 3000),
        unit("界", 3, 4, 3000, 4000),
    ]
    validate_alignment(good, text, 4000)

    # Overlap between adjacent units.
    overlap = [good[0], unit("好", 1, 2, 999, 2000), good[2], good[3]]
    with pytest.raises(AlignmentValidationError, match="分块 4 对齐校验失败：相邻单元时间重叠"):
        validate_alignment(overlap, text, 4000, chunk_index=4)

    # Start time goes backwards.
    backwards = [good[0], good[1], good[2], unit("界", 3, 4, 1500, 4000)]
    with pytest.raises(AlignmentValidationError, match="时间重叠|未单调"):
        validate_alignment(backwards, text, 4000)

    # Exceeds chunk length.
    beyond = [good[0], good[1], good[2], unit("界", 3, 4, 3000, 4001)]
    with pytest.raises(AlignmentValidationError, match="超出分块音频范围"):
        validate_alignment(beyond, text, 4000)
    # Zero-duration unit at chunk end is allowed.
    validate_alignment(
        [good[0], good[1], good[2], unit("界", 3, 4, 4000, 4000)],
        text,
        4000,
    )
    # Invalid chunk length.
    with pytest.raises(AlignmentValidationError, match="分块音频长度无效"):
        validate_alignment([], "abc", 0)


def test_validate_alignment_rejects_coverage_and_content_problems():
    text = "你好世界"
    units = [
        unit("你", 0, 1, 0, 1000),
        unit("好", 1, 2, 1000, 2000),
        unit("世", 2, 3, 2000, 3000),
    ]
    with pytest.raises(AlignmentValidationError, match="未覆盖全部非标点词元（已覆盖 3/4"):
        validate_alignment(units, text, 4000)

    # Missing middle token (skipped char) with valid-looking ranges.
    skipped = [
        unit("你", 0, 1, 0, 1000),
        unit("世", 2, 3, 2000, 3000),
        unit("界", 3, 4, 3000, 4000),
    ]
    with pytest.raises(AlignmentValidationError, match="遗漏了 1 个非标点字符"):
        validate_alignment(skipped, text, 4000)

    # Duplicate coverage.
    duplicate = [
        unit("你", 0, 1, 0, 500),
        unit("你", 0, 1, 500, 1000),
        unit("好", 1, 2, 1000, 2000),
        unit("世", 2, 3, 2000, 3000),
        unit("界", 3, 4, 3000, 4000),
    ]
    with pytest.raises(AlignmentValidationError, match="重复覆盖"):
        validate_alignment(duplicate, text, 4000)

    # Text content does not match the raw character range.
    wrong_text = [
        unit("你", 0, 1, 0, 1000),
        unit("坏", 1, 2, 1000, 2000),
        unit("世", 2, 3, 2000, 3000),
        unit("界", 3, 4, 3000, 4000),
    ]
    with pytest.raises(AlignmentValidationError, match="文本与原文字符不一致"):
        validate_alignment(wrong_text, text, 4000)

    # Invalid char range.
    bad_range = [
        unit("你", 0, 1, 0, 1000),
        unit("好", 1, 9, 1000, 2000),
    ]
    with pytest.raises(AlignmentValidationError, match="字符区间无效"):
        validate_alignment(bad_range, text, 4000)
    empty_range = [unit("你", 0, 0, 0, 1000)]
    with pytest.raises(AlignmentValidationError, match="字符区间无效"):
        validate_alignment(empty_range, text, 4000)

    # Punctuation-only unit.
    punctuation_unit = [unit("，", 0, 1, 0, 1000)]
    with pytest.raises(AlignmentValidationError, match="不含可对齐字符"):
        validate_alignment(punctuation_unit, "，你好", 4000)

    # Units returned for punctuation-only text.
    with pytest.raises(AlignmentValidationError, match="文本没有可对齐的词元"):
        validate_alignment([unit("，", 0, 1, 0, 1000)], "，。", 1000)
