from __future__ import annotations

import pytest

from voice2srt.subtitle.pauses import PauseAnalysis, PauseBoundary, PauseCategory
from voice2srt.text.punctuation import (
    PunctuationKind,
    filter_punctuation,
    rebuild_punctuation,
)
from voice2srt.text.tokens import TokenKind, scan_text
from tests.text.helpers import make_units

pytestmark = pytest.mark.unit


def pauses_for(categories):
    boundaries = tuple(
        PauseBoundary(
            index=index,
            left_unit_index=index,
            right_unit_index=index + 1,
            gap_samples=0,
            gap_s=0.0,
            silence_ratio=0.0,
            protected=False,
            category=PauseCategory(category),
            reason="test",
        )
        for index, category in enumerate(categories)
    )
    return PauseAnalysis(boundaries=boundaries, vad_available=True)


def build(text: str, categories, keep: bool = True, *, spans=None, gaps=None):
    units = make_units(text, spans=spans, gaps=gaps)
    scanned = scan_text(text, units)
    assert len(categories) == max(0, len(units) - 1)
    pauses = pauses_for(categories)
    return rebuild_punctuation(scanned, pauses, keep_comma_period=keep)


# ---------------------------------------------------------------------------
# Chinese punctuation rebuild matrix
# ---------------------------------------------------------------------------


def test_rebuild_chinese_comma_period_and_toggle():
    text = "今天，我们去公园。你呢？"
    # 9 words: 今 天 我 们 去 公 园 你 呢 (boundaries are between words)
    categories = ["none", "clause", "none", "none", "none", "none", "sentence", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.canonical_text == text
    assert keep.text == "今天，我们去公园。你呢？"
    assert hidden.text == "今天我们去公园你呢？"
    # Canonical tokens are identical except the visibility flag; toggling only
    # hides clause comma/period tokens.
    assert keep.tokens == hidden.tokens
    hidden_tokens = filter_punctuation(keep.tokens, keep_comma_period=False)
    visible_punct = [
        token.text
        for token in hidden_tokens
        if token.kind is TokenKind.PUNCT
    ]
    assert "，" not in visible_punct
    assert "。" not in visible_punct
    assert "？" in visible_punct
    # Boundary metadata.
    assert keep.boundaries[1].clause_break is True
    assert keep.boundaries[1].category is PauseCategory.CLAUSE
    assert keep.boundaries[6].sentence_break is True
    assert keep.boundaries[6].style_language == "zh"


def test_rebuild_replaces_native_comma_at_sentence_pause_and_inserts_for_empty_clusters():
    text = "今天我们去公园你呢"
    # 9 words: 今 天 我 们 去 公 园 你 呢
    categories = ["none", "clause", "none", "none", "none", "none", "sentence", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.text == "今天，我们去公园。你呢"
    assert hidden.text == "今天我们去公园你呢"

    # Native comma at a large pause is replaced by a full stop.
    text2 = "他说今天，明天会下雨"
    # 9 words: 他 说 今 天 明 天 会 下 雨
    categories2 = ["none", "none", "none", "sentence", "none", "none", "none", "none"]
    rebuilt = build(text2, categories2, keep=True)
    assert rebuilt.text == "他说今天。明天会下雨"
    # With punctuation disabled the rebuilt comma/period is hidden too.
    assert build(text2, categories2, keep=False).text == "他说今天明天会下雨"


def test_native_clause_comma_period_preserved_at_none_boundary_and_toggle_hides():
    text = "今天，我们去公园。你呢？"
    categories = ["none"] * 8
    result_keep = build(text, categories, keep=True)
    result_hidden = build(text, categories, keep=False)
    # Model punctuation is kept when no pause contradicts it (UAT punctuation
    # cue splitting); the comma/period toggle still hides only clause marks.
    assert result_keep.text == "今天，我们去公园。你呢？"
    assert result_hidden.text == "今天我们去公园你呢？"
    assert result_keep.canonical_text == "今天，我们去公园。你呢？"
    assert result_keep.boundaries[1].clause_break is True
    assert result_keep.boundaries[6].sentence_break is True


def test_protected_decimal_thousands_and_version_never_removed():
    text = "准确率是98.5%。"
    # words: 准 确 率 是 98.5  (5 words)
    result_keep = build(text, ["none"] * 4, keep=True)
    result_hidden = build(text, ["none"] * 4, keep=False)
    assert result_keep.text == "准确率是98.5%。"
    assert result_hidden.text == "准确率是98.5%"

    text2 = "订单1,000件，金额3.14万元。"
    # words: 订 单 1,000 件 金 额 3.14 万 元 (9 words)
    categories2 = ["none", "none", "none", "clause", "none", "none", "none", "none"]
    keep2 = build(text2, categories2, keep=True)
    hidden2 = build(text2, categories2, keep=False)
    assert keep2.text == "订单1,000件，金额3.14万元。"
    assert hidden2.text == "订单1,000件金额3.14万元"
    # Internal punctuation characters are inside word tokens, untouched.
    word_texts = [token.text for token in keep2.word_tokens]
    assert "1,000" in word_texts and "3.14" in word_texts

    text3 = "版本v1.2.3已发布。"
    # words: 版 本 v1.2.3 已 发 布 (6 words)
    keep3 = build(text3, ["none"] * 5, keep=True)
    hidden3 = build(text3, ["none"] * 5, keep=False)
    assert keep3.text == "版本v1.2.3已发布。"
    assert hidden3.text == "版本v1.2.3已发布"
    assert any(token.text == "v1.2.3" for token in keep3.word_tokens)


def test_protected_abbreviation_keeps_period_in_both_modes():
    text = "Mr. Smith is here."
    # words: Mr Smith is here (4 words); "Mr." protected span covers period
    categories = ["none", "none", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.text == "Mr. Smith is here."
    assert hidden.text == "Mr. Smith is here"
    # Period after Mr is a protected literal token, not clause punctuation.
    literals = [token for token in keep.tokens if token.kind is TokenKind.LITERAL]
    assert any(token.text == "." and token.protected for token in literals)
    # The unprotected final period is the only clause period token in suffix.
    assert keep.boundaries[-1].tokens[0].punct_kind is PunctuationKind.PERIOD


def test_question_exclamation_and_ellipsis_are_always_preserved():
    text = "真的吗？太好了！等等……"
    # words: 真 的 吗 太 好 了 等 等 (8 words)
    categories = ["none", "none", "sentence", "none", "none", "none", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    expected = "真的吗？太好了！等等……"
    assert keep.text == expected
    assert hidden.text == expected
    # No extra period inserted when terminal punctuation exists.
    assert "。？" not in keep.text and "？！" not in keep.text

    # Cluster with both ? and ! stays intact and doesn't get a period.
    text2 = "真的吗？！太好了"
    # words: 真 的 吗 太 好 了 (6 words)
    rebuilt = build(text2, ["none", "none", "sentence", "none", "none"], keep=True)
    assert rebuilt.text == "真的吗？！太好了"


def test_other_punctuation_dunhao_colon_semicolon_are_preserved():
    text = "苹果、香蕉和橘子。"
    # words: 苹 果 香 蕉 和 橘 子 (7 words)
    categories = ["none"] * 6
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.text == "苹果、香蕉和橘子。"
    assert hidden.text == "苹果、香蕉和橘子"

    # Colon + opening quote at a clause boundary: no extra comma after colon.
    text2 = "他说：“今天下雨。”然后走了。"
    # words: 他 说 今 天 下 雨 然 后 走 了 (10 words)
    categories2 = [
        "none",       # 他-说
        "clause",     # 说-今 cluster ：“
        "none",       # 今-天
        "none",       # 天-下
        "none",       # 下-雨
        "sentence",   # 雨-然 cluster 。”
        "none",       # 然-后
        "none",       # 后-走
        "none",       # 走-了
    ]
    keep2 = build(text2, categories2, keep=True)
    hidden2 = build(text2, categories2, keep=False)
    assert keep2.text == "他说：“今天下雨。”然后走了。"
    assert hidden2.text == "他说：“今天下雨”然后走了"
    # The colon/opening quote cluster has no inserted comma.
    assert keep2.boundaries[1].tokens[0].text == "："
    assert "，：" not in keep2.text
    # Closing quote stays after the rebuilt period (Chinese style).
    boundary5_text = keep2.boundaries[5].text
    assert boundary5_text == "。”"


def test_semicolon_colon_dunhao_mark_clause_break_even_without_clause_pause():
    text = "第一项；第二项、第三项：结束"
    # words: 第 一 项 第 二 项 第 三 项 结 束 (11 words)
    categories = ["none"] * 10
    result = build(text, categories, keep=True)
    assert result.text == text
    # Boundaries after 项 (first), 项 (second), 项 (third) are clause breaks via punctuation.
    assert result.boundaries[2].clause_break is True  # ；
    assert result.boundaries[5].clause_break is True  # 、
    assert result.boundaries[8].clause_break is True  # ：
    assert result.boundaries[0].clause_break is False
    # Punctuation preservation means same text with keep=False (no comma/period touched).
    assert build(text, categories, keep=False).text == text


def test_english_style_spacing_and_quotes():
    text = "Hello, world. This is fine!"
    # words: Hello world This is fine (5 words)
    categories = ["clause", "sentence", "none", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.text == "Hello, world. This is fine!"
    assert hidden.text == "Hello world This is fine!"
    assert keep.boundaries[0].style_language == "en"
    assert keep.boundaries[0].text == ", "
    assert keep.boundaries[1].text == ". "
    assert keep.boundaries[0].clause_break is True
    assert keep.boundaries[1].sentence_break is True

    # Extra spaces around an English comma collapse to one.
    text2 = "Hello,  world"
    result2 = build(text2, ["clause"], keep=True)
    assert result2.text == "Hello, world"
    assert build(text2, ["clause"], keep=False).text == "Hello world"

    # Inserted English punctuation goes outside the closing quote.
    text3 = 'Hello "world" Next'
    # auto tokens: Hello, world, Next; boundary after world is sentence end.
    result3 = build(text3, ["none", "sentence"], keep=True)
    assert result3.text == 'Hello "world". Next'
    assert build(text3, ["none", "sentence"], keep=False).text == 'Hello "world" Next'


def test_chinese_adjacent_spaces_removed_around_rebuilt_punctuation():
    text = "你好 ， 世界"
    # words: 你 好 世 界; boundary after 好 is clause pause.
    result = build(text, ["none", "clause", "none"], keep=True)
    assert result.text == "你好，世界"


def test_no_inserted_period_after_question_mark_at_sentence_boundary():
    text = "你好吗？我很好。"
    # words: 你 好 吗 我 很 好 (6 words)
    categories = ["none", "none", "sentence", "none", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.text == "你好吗？我很好。"
    assert hidden.text == "你好吗？我很好"
    assert keep.boundaries[2].text == "？"


def test_mixed_sentence_style_english_sentence_after_chinese_sentence():
    text = "你好。Hello world."
    # words: 你 好 Hello world (4 words): boundary 1 is after 好, before Hello.
    categories = ["none", "sentence", "none"]
    keep = build(text, categories, keep=True)
    hidden = build(text, categories, keep=False)
    assert keep.text == "你好。Hello world."
    # Chinese sentence context for boundary after 好 (zh full stop).
    assert keep.boundaries[1].style_language == "zh"
    # Last sentence is English: final period is halfwidth "." (raw suffix preserved).
    assert keep.boundaries[-1].style_language == "en"
    assert keep.text.endswith(".")
    assert hidden.text == "你好Hello world"


def test_boundary_counts_and_empty_units_errors():
    scanned = scan_text("你好", make_units("你好"))
    with pytest.raises(ValueError, match="停顿分类边界数"):
        rebuild_punctuation(scanned, pauses_for([]))

    # No aligned units: scanned tokens kept as prefix, no boundaries.
    scanned_empty = scan_text("hello")
    result = rebuild_punctuation(scanned_empty, PauseAnalysis((), True))
    assert result.word_tokens == ()
    assert result.boundaries == ()
    assert result.text == "hello"
    assert result.keep_comma_period is True
