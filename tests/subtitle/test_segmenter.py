from __future__ import annotations

from voice2srt.config import LayoutConfig
from voice2srt.subtitle.segmenter import segment_cues
from voice2srt.subtitle.srt import samples_to_ms, validate_cues
from voice2srt.subtitle.pauses import PauseAnalysis, PauseBoundary, PauseCategory
from voice2srt.text.punctuation import rebuild_punctuation
from voice2srt.text.tokens import scan_text
from voice2srt.text.wrapper import (
    LINE_END_FORBIDDEN,
    LINE_START_FORBIDDEN,
    display_width,
    line_width_limit,
)
from tests.text.helpers import make_units

import pytest

pytestmark = pytest.mark.unit


def pauses_for(categories):
    return PauseAnalysis(
        boundaries=tuple(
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
        ),
        vad_available=True,
    )


def build(
    text,
    categories,
    *,
    keep=True,
    gaps=None,
    spans=None,
    unit_samples=1000,
    durations=None,
    layout=None,
    total_samples=None,
):
    units = make_units(
        text,
        gaps=gaps,
        spans=spans,
        unit_samples=unit_samples,
        durations=durations,
    )
    scanned = scan_text(text, units)
    assert len(categories) == max(0, len(units) - 1), (len(categories), len(units))
    transcript = rebuild_punctuation(scanned, pauses_for(categories), keep_comma_period=keep)
    if total_samples is None:
        total_samples = max((unit.end_sample for unit in units), default=1)
    result = segment_cues(transcript, layout, total_samples=total_samples)
    return units, transcript, result


def assert_valid_result(result, layout, total_samples):
    total_ms = max(1, samples_to_ms(total_samples))
    validate_cues(result.cues, total_ms)
    assert len(result.spans) == len(result.cues)
    max_cue_samples = int(round(layout.max_cue_duration_s * 16000))
    for span, cue in zip(result.spans, result.cues):
        assert span.start_sample <= span.end_sample
        assert span.end_sample - span.start_sample <= max_cue_samples
        if layout.single_line:
            assert len(span.lines) == 1
            assert len(cue.lines) == 1
            assert "\n" not in span.text
            line = span.lines[0]
            assert line and line.strip() == line
        else:
            assert 1 <= len(span.lines) <= layout.max_lines
            for line in span.lines:
                assert line and line.strip() == line
                assert line[0] not in LINE_START_FORBIDDEN
                assert line[-1] not in LINE_END_FORBIDDEN
                assert display_width(line) <= line_width_limit(line, layout)
        assert cue.lines == span.lines
    for previous, current in zip(result.cues, result.cues[1:]):
        assert current.start_ms >= previous.end_ms


# ---------------------------------------------------------------------------
# Basic cue generation / punctuation toggle
# ---------------------------------------------------------------------------


def test_basic_chinese_cues_and_punctuation_toggle_invariance():
    text = "今天，我们去公园。你呢？"
    # 9 words: 今 天 我 们 去 公 园 你 呢
    categories = ["none", "clause", "none", "none", "none", "none", "sentence", "none"]
    gaps = [0, 6400, 0, 0, 0, 0, 16000, 0]
    layout = LayoutConfig()
    units, transcript, keep = build(
        text, categories, keep=True, gaps=gaps, unit_samples=1000, layout=layout
    )
    _, _, hidden = build(
        text, categories, keep=False, gaps=gaps, unit_samples=1000, layout=layout
    )
    total = units[-1].end_sample
    assert_valid_result(keep, layout, total)
    assert_valid_result(hidden, layout, total)

    # Every comma/period boundary now ends a cue, even when the old cue would fit.
    assert [span.text for span in keep.spans] == ["今天，", "我们去公园。", "你呢？"]
    assert [span.text for span in hidden.spans] == ["今天", "我们去公园", "你呢？"]
    # Toggling never changes cue count or timing.
    assert len(keep.cues) == len(hidden.cues) == 3
    assert [(c.start_ms, c.end_ms) for c in keep.cues] == [
        (c.start_ms, c.end_ms) for c in hidden.cues
    ]
    assert [(s.start_sample, s.end_sample) for s in keep.spans] == [
        (s.start_sample, s.end_sample) for s in hidden.spans
    ]
    # Times equal first/last word unit samples exactly.
    assert keep.spans[0].start_sample == units[0].start_sample
    assert keep.spans[0].end_sample == units[1].end_sample
    assert keep.spans[1].start_sample == units[2].start_sample
    assert keep.spans[1].end_sample == units[6].end_sample
    assert keep.spans[2].start_sample == units[7].start_sample
    assert keep.spans[2].end_sample == units[8].end_sample
    assert keep.spans[0].start_word_index == 0
    assert keep.spans[0].end_word_index == 1
    assert keep.spans[1].start_word_index == 2
    assert keep.spans[1].end_word_index == 6
    assert keep.spans[2].start_word_index == 7
    assert keep.spans[2].end_word_index == 8
    # Canonical punctuation is identical; only filtering differs.
    assert transcript.canonical_text == "今天，我们去公园。你呢？"
    # Cue ms are integer sample conversions (no drift).
    for span, cue in zip(keep.spans, keep.cues):
        assert cue.start_ms == samples_to_ms(span.start_sample)
        assert cue.end_ms == samples_to_ms(span.end_sample)


def test_pause_fixture_sentence_clause_none_and_protected_numbers():
    # 1.0 s -> sentence, 0.4 s -> clause, 0.1 s -> none (gap-only pauses here).
    text = "甲乙丙丁"
    categories = ["sentence", "clause", "none"]
    gaps = [16000, 6400, 1600]
    layout = LayoutConfig()
    units, _, keep = build(
        text, categories, keep=True, gaps=gaps, unit_samples=1000, layout=layout
    )
    _, _, hidden = build(
        text, categories, keep=False, gaps=gaps, unit_samples=1000, layout=layout
    )
    assert [span.text for span in keep.spans] == ["甲。", "乙，", "丙丁"]
    assert [span.text for span in hidden.spans] == ["甲", "乙", "丙丁"]
    assert [(s.start_sample, s.end_sample) for s in keep.spans] == [
        (s.start_sample, s.end_sample) for s in hidden.spans
    ]
    assert_valid_result(keep, layout, units[-1].end_sample)

    # Protected decimal inside a huge pause boundary: no punctuation inserted.
    text2 = "3.14"
    units2 = make_units(
        text2,
        spans=[(0, 1), (2, 4)],
        gaps=[32000],
        unit_samples=2000,
    )
    scanned2 = scan_text(text2, units2)
    from voice2srt.subtitle.pauses import classify_pauses

    pauses2 = classify_pauses(units2, text2, None)
    assert pauses2.categories == (PauseCategory.NONE,)
    transcript2 = rebuild_punctuation(scanned2, pauses2, keep_comma_period=True)
    result2 = segment_cues(transcript2, layout, total_samples=units2[-1].end_sample)
    assert len(result2.spans) == 1
    assert result2.spans[0].text == "3.14"


def test_protected_thousands_and_decimal_toggle_timing_identical():
    text = "订单1,000件，金额3.14万元。"
    # words: 订 单 1,000 件 金 额 3.14 万 元 (9 words)
    categories = ["none", "none", "none", "clause", "none", "none", "none", "none"]
    gaps = [0, 0, 0, 12800, 0, 0, 0, 0]
    layout = LayoutConfig()
    units, _, keep = build(
        text, categories, keep=True, gaps=gaps, unit_samples=1000, layout=layout
    )
    _, _, hidden = build(
        text, categories, keep=False, gaps=gaps, unit_samples=1000, layout=layout
    )
    assert [span.text for span in keep.spans] == ["订单1,000件，", "金额3.14万元。"]
    assert [span.text for span in hidden.spans] == ["订单1,000件", "金额3.14万元"]
    assert len(keep.cues) == len(hidden.cues) == 2
    assert [(c.start_ms, c.end_ms) for c in keep.cues] == [
        (c.start_ms, c.end_ms) for c in hidden.cues
    ]
    assert_valid_result(keep, layout, units[-1].end_sample)


# ---------------------------------------------------------------------------
# Sentence / clause boundaries and punctuation-driven sentence breaks
# ---------------------------------------------------------------------------


def test_sentences_never_merge_across_sentence_boundary():
    text = "你好。世界"
    # words: 你 好 世 界; boundary after 好 is SENTENCE.
    categories = ["none", "sentence", "none"]
    layout = LayoutConfig()
    units, _, result = build(text, categories, keep=True, unit_samples=1000, layout=layout)
    assert [span.text for span in result.spans] == ["你好。", "世界"]
    assert len(result.cues) == 2
    assert result.spans[0].end_word_index == 1
    assert result.spans[1].start_word_index == 2
    assert_valid_result(result, layout, units[-1].end_sample)


def test_native_question_mark_breaks_sentence_even_at_short_pause():
    text = "你好吗？我很好"
    # words: 你 好 吗 我 很 好; all pause categories NONE; native ？ splits sentence.
    categories = ["none"] * 5
    layout = LayoutConfig()
    units, _, result = build(text, categories, keep=True, unit_samples=1000, layout=layout)
    assert [span.text for span in result.spans] == ["你好吗？", "我很好"]
    assert len(result.cues) == 2
    assert result.spans[0].end_word_index == 2
    assert result.spans[1].start_word_index == 3
    assert_valid_result(result, layout, units[-1].end_sample)


def test_quotes_and_opening_quote_attached_to_correct_cue():
    text = "他说：“今天下雨。”然后走了。"
    # words: 他 说 今 天 下 雨 然 后 走 了 (10 words)
    categories = ["none", "clause", "none", "none", "none", "sentence", "none", "none", "none"]
    gaps = [0, 6400, 0, 0, 0, 16000, 0, 0, 0]
    layout = LayoutConfig()
    units, _, keep = build(
        text, categories, keep=True, gaps=gaps, unit_samples=1000, layout=layout
    )
    _, _, hidden = build(
        text, categories, keep=False, gaps=gaps, unit_samples=1000, layout=layout
    )
    assert [span.text for span in keep.spans] == ["他说：", "“今天下雨。”", "然后走了。"]
    assert [span.text for span in hidden.spans] == ["他说：", "“今天下雨”", "然后走了"]
    assert [(s.start_sample, s.end_sample) for s in keep.spans] == [
        (s.start_sample, s.end_sample) for s in hidden.spans
    ]
    assert_valid_result(keep, layout, units[-1].end_sample)

    # Opening quote of the next sentence stays with the next cue; separator
    # space at the cue boundary is dropped.
    text2 = "第一句。 “第二句”"
    # words: 第 一 句 第 二 句 (6 words); boundary 2 is after first 句.
    categories2 = ["none", "none", "sentence", "none", "none"]
    units2, _, result2 = build(
        text2, categories2, keep=True, gaps=[0, 16000, 0, 0, 0], unit_samples=1000, layout=layout
    )
    assert [span.text for span in result2.spans] == ["第一句。", "“第二句”"]
    assert_valid_result(result2, layout, units2[-1].end_sample)


def test_english_sentence_wrapping_and_toggle():
    text = "Hello, world. This is fine!"
    categories = ["clause", "sentence", "none", "none"]
    layout = LayoutConfig()
    units, _, keep = build(text, categories, keep=True, unit_samples=1000, layout=layout)
    _, _, hidden = build(text, categories, keep=False, unit_samples=1000, layout=layout)
    assert [span.text for span in keep.spans] == ["Hello,", "world.", "This is fine!"]
    assert [span.text for span in hidden.spans] == ["Hello", "world", "This is fine!"]
    assert [(c.start_ms, c.end_ms) for c in keep.cues] == [
        (c.start_ms, c.end_ms) for c in hidden.cues
    ]
    assert_valid_result(keep, layout, units[-1].end_sample)


# ---------------------------------------------------------------------------
# Long-sentence splitting: clause -> largest pause -> balanced word boundary
# ---------------------------------------------------------------------------


def test_long_sentence_splits_prefer_clause_boundary():
    text = "一二三四五六，七八九十十一十"
    # words: 13 Chinese chars; comma after word 5; clause boundary at index 5.
    categories = ["none"] * 5 + ["clause"] + ["none"] * 6
    layout = LayoutConfig()
    units, _, result = build(
        text, categories, keep=True, unit_samples=8000, layout=layout
    )
    total_duration = units[-1].end_sample - units[0].start_sample
    assert total_duration > 6 * 16000
    assert [span.text for span in result.spans] == ["一二三四五六，", "七八九十十一十"]
    assert result.spans[0].end_word_index == 5
    assert result.spans[1].start_word_index == 6
    assert_valid_result(result, layout, units[-1].end_sample)
    # keep=False same timing/count.
    _, _, hidden = build(
        text, categories, keep=False, unit_samples=8000, layout=layout
    )
    assert [(c.start_ms, c.end_ms) for c in hidden.cues] == [
        (c.start_ms, c.end_ms) for c in result.cues
    ]
    assert [span.text for span in hidden.spans] == ["一二三四五六", "七八九十十一十"]


def test_long_sentence_splits_at_largest_internal_pause():
    text = "一二三四五六七八九十"
    categories = ["none"] * 9
    gaps = [0, 0, 0, 0, 24000, 0, 0, 0, 0]  # 1.5 s pause between word 4 and 5
    layout = LayoutConfig()
    units, _, result = build(
        text, categories, keep=True, gaps=gaps, unit_samples=8000, layout=layout
    )
    assert [(span.start_word_index, span.end_word_index) for span in result.spans] == [
        (0, 4),
        (5, 9),
    ]
    assert [span.text for span in result.spans] == ["一二三四五", "六七八九十"]
    assert_valid_result(result, layout, units[-1].end_sample)


def test_long_sentence_balances_word_boundaries_and_never_loses_text():
    text = "一" * 15
    categories = ["none"] * 14
    layout = LayoutConfig()
    units, _, result = build(
        text, categories, keep=True, unit_samples=8000, layout=layout
    )
    assert len(result.spans) == 2
    assert result.spans[0].end_word_index == 6
    assert result.spans[1].start_word_index == 7
    assert "".join(span.text for span in result.spans) == text
    assert_valid_result(result, layout, units[-1].end_sample)

    # 25 units need at least 3 cues (12.5 s > 6 s per cue); no text lost/repeated.
    text2 = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地玄"
    assert len(text2) == 25
    units2, _, result2 = build(
        text2, ["none"] * 24, keep=True, unit_samples=8000, layout=layout
    )
    assert len(result2.spans) >= 3
    assert "".join(span.text for span in result2.spans) == text2
    assert all(span.end_sample - span.start_sample <= 6 * 16000 for span in result2.spans)
    # Word coverage is contiguous and complete.
    expected_start = 0
    for span in result2.spans:
        assert span.start_word_index == expected_start
        expected_start = span.end_word_index + 1
    assert expected_start == 25
    assert_valid_result(result2, layout, units2[-1].end_sample)


def test_default_single_line_cue_has_no_newline_and_keeps_word_whole():
    text = "设备小型化一直是技术演进的核心方向"
    # 17 chars: old wrapper split between 技/术 at 16 cells.
    categories = ["none"] * 16
    layout = LayoutConfig()
    units, _, result = build(text, categories, keep=True, unit_samples=1000, layout=layout)
    assert len(result.spans) == 1
    assert result.spans[0].lines == (text,)
    assert "\n" not in result.spans[0].text
    assert "技术" in result.spans[0].text
    assert_valid_result(result, layout, units[-1].end_sample)


def test_line_wrap_limit_forces_extra_cue_split_instead_of_narrowing():
    # Legacy multi-line wrapping (single_line=False): 40 CJK chars: width 80
    # cells, two lines hold at most 64 cells -> must split.
    text = "天" * 40
    categories = ["none"] * 39
    layout = LayoutConfig(single_line=False)
    units, _, result = build(
        text, categories, keep=True, unit_samples=1000, layout=layout
    )
    assert len(result.spans) >= 2
    assert "".join(
        "".join(span.lines) for span in result.spans
    ) == text
    assert_valid_result(result, layout, units[-1].end_sample)

    # 30 CJK chars fit one cue over two lines (15 + 15).
    text2 = "地" * 30
    units2, _, result2 = build(
        text2, ["none"] * 29, keep=True, unit_samples=1000, layout=layout
    )
    assert len(result2.spans) == 1
    assert len(result2.spans[0].lines) == 2
    assert [display_width(line) for line in result2.spans[0].lines] == [30, 30]
    assert_valid_result(result2, layout, units2[-1].end_sample)


def test_reading_speed_warning_does_not_change_timing():
    text = "你好世界"
    # 4 chars over 0.25 s (4 * 1000 samples) = 16 chars/s > threshold 5.
    layout = LayoutConfig(cjk_cps_warn=5.0)
    units, _, result = build(
        text, ["none"] * 3, keep=True, unit_samples=1000, layout=layout
    )
    assert len(result.reading_speed_warnings) == 1
    assert "阅读速度" in result.reading_speed_warnings[0]
    assert len(result.cues) == 1
    assert result.cues[0].start_ms == 0
    assert result.cues[0].end_ms == samples_to_ms(units[-1].end_sample)
    # Normal threshold does not warn with slower speech (4 chars over 1 s).
    normal_units, _, normal = build(
        text, ["none"] * 3, keep=True, unit_samples=4000, layout=LayoutConfig()
    )
    assert normal.reading_speed_warnings == ()
    assert normal.cues[0].end_ms == samples_to_ms(normal_units[-1].end_sample)
    # English reading speed threshold uses latin_cps_warn.
    english_layout = LayoutConfig(latin_cps_warn=10.0)
    _, _, english = build(
        "Hello world", ["none"], keep=True, unit_samples=1000, layout=english_layout
    )
    assert all("阅读速度" in warning for warning in english.reading_speed_warnings)
    assert english.cues[0].end_ms == samples_to_ms(2000)


def test_zero_duration_units_get_minimal_fit_without_averaging():
    text = "你好"
    layout = LayoutConfig()
    units, _, result = build(
        text,
        ["none"],
        keep=True,
        durations=[0, 0],
        total_samples=16000,
        layout=layout,
    )
    assert result.spans[0].start_sample == units[0].start_sample == 0
    assert result.spans[0].end_sample == units[1].end_sample == 0
    assert len(result.cues) == 1
    assert result.cues[0].end_ms > result.cues[0].start_ms
    validate_cues(result.cues, samples_to_ms(16000))


def test_aligned_unit_spanning_internal_comma_is_filtered_and_wrapped_without_duplication():
    # Qwen aligner can merge latin tokens across punctuation: raw slice
    # "devpty，SSH" becomes one timed unit "devptySSH". Display tokens must
    # still split at the comma for filtering/wrapping, without duplicating it.
    from voice2srt.core.models import AlignedUnit
    from voice2srt.subtitle.pauses import PauseAnalysis

    text = "看devpty，SSH很常见"
    units = [
        AlignedUnit("看", 0, 1, 0, 1000),
        AlignedUnit("devptySSH", 1, 11, 1000, 3000),
        AlignedUnit("很", 11, 12, 3000, 4000),
        AlignedUnit("常", 12, 13, 4000, 5000),
        AlignedUnit("见", 13, 14, 5000, 6000),
    ]
    scanned = scan_text(text, units)
    categories = ["none"] * 4
    transcript_t = rebuild_punctuation(scanned, pauses_for(categories), keep_comma_period=True)
    transcript_f = rebuild_punctuation(scanned, pauses_for(categories), keep_comma_period=False)
    layout = LayoutConfig(cjk_line_width=8, latin_line_width=16, single_line=False)
    result_t = segment_cues(transcript_t, layout, total_samples=6000)
    result_f = segment_cues(transcript_f, layout, total_samples=6000)

    assert transcript_t.canonical_text == text
    assert transcript_t.text == "看devpty，SSH很常见"
    assert transcript_f.text == "看devptySSH很常见"
    # Canonical tokens expose the internal comma as a filterable punctuation token.
    assert any(t.punct_kind is not None and t.text == "，" for t in transcript_t.tokens)

    assert len(result_t.cues) == len(result_f.cues) == 1
    assert result_t.cues[0].start_ms == result_f.cues[0].start_ms
    assert result_t.cues[0].end_ms == result_f.cues[0].end_ms
    assert result_t.spans[0].start_sample == 0
    assert result_t.spans[0].end_sample == 6000
    assert len(result_t.spans[0].lines) == 2
    assert len(result_f.spans[0].lines) == 2
    # No token duplication: concatenating visible lines gives the full text.
    assert "".join(result_t.spans[0].lines) == "看devpty，SSH很常见"
    assert "".join(result_f.spans[0].lines) == "看devptySSH很常见"
    assert "，" not in result_f.spans[0].text
    assert result_t.spans[0].text.count("devpty") == 1
    assert result_f.spans[0].text.count("devpty") == 1
    for span in (result_t.spans[0], result_f.spans[0]):
        for line in span.lines:
            assert display_width(line) <= 16
            assert line[0] not in LINE_START_FORBIDDEN
            assert line[-1] not in LINE_END_FORBIDDEN


@pytest.mark.parametrize(
    ("text", "categories", "expected_keep", "expected_hidden"),
    [
        ("甲乙丙", ["clause", "none"], ["甲，", "乙丙"], ["甲", "乙丙"]),
        ("甲乙丙", ["sentence", "none"], ["甲。", "乙丙"], ["甲", "乙丙"]),
        ("甲？乙", ["none"], ["甲？", "乙"], ["甲？", "乙"]),
        ("甲！乙", ["none"], ["甲！", "乙"], ["甲！", "乙"]),
        ("甲、乙", ["none"], ["甲、", "乙"], ["甲、", "乙"]),
        ("甲；乙", ["none"], ["甲；", "乙"], ["甲；", "乙"]),
        ("甲：乙", ["none"], ["甲：", "乙"], ["甲：", "乙"]),
        ("甲……乙", ["none"], ["甲……", "乙"], ["甲……", "乙"]),
    ],
)
def test_punctuation_strategy_splits_at_every_pause_punctuation(
    text, categories, expected_keep, expected_hidden
):
    layout = LayoutConfig()
    units, _, keep = build(text, categories, keep=True, unit_samples=1000, layout=layout)
    _, _, hidden = build(text, categories, keep=False, unit_samples=1000, layout=layout)
    assert [span.text for span in keep.spans] == expected_keep
    assert [span.text for span in hidden.spans] == expected_hidden
    assert len(keep.cues) == len(hidden.cues) == len(expected_keep)
    assert [(c.start_ms, c.end_ms) for c in keep.cues] == [
        (c.start_ms, c.end_ms) for c in hidden.cues
    ]
    assert "".join(span.text for span in keep.spans).replace("，", "").replace("。", "") == (
        "".join(span.text for span in hidden.spans)
    )
    assert_valid_result(keep, layout, units[-1].end_sample)
    assert_valid_result(hidden, layout, units[-1].end_sample)


def test_split_on_punctuation_can_be_disabled_in_layout_config():
    text = "今天，我们去公园。"
    categories = ["none", "clause", "none", "none", "none", "none"]
    layout = LayoutConfig(split_on_punctuation=False)
    units, _, result = build(text, categories, keep=True, unit_samples=1000, layout=layout)
    assert [span.text for span in result.spans] == ["今天，我们去公园。"]
    assert_valid_result(result, layout, units[-1].end_sample)


def test_protected_number_punctuation_is_not_a_split_boundary():
    text = "时间12:30开始"
    units, _, result = build(text, ["none"] * 4, keep=True)
    # "12:30" is one protected token; no cue split inside it.
    assert "12:30" in result.spans[0].text
    assert len(result.spans) == 1
    assert result.spans[0].text == "时间12:30开始"


def test_native_comma_between_latin_words_at_none_pause_is_kept_and_splits_cue():
    text = "还有DEV TTY，SSH去会话"
    # units: 还 有 DEV TTY SSH 去 会 话 (8 units, all pause categories NONE)
    units, _, keep = build(text, ["none"] * 7, keep=True, layout=LayoutConfig())
    _, _, hidden = build(text, ["none"] * 7, keep=False, layout=LayoutConfig())
    assert [span.text for span in keep.spans] == ["还有DEV TTY，", "SSH去会话"]
    assert [span.text for span in hidden.spans] == ["还有DEV TTY", "SSH去会话"]
    assert "TTYSSH" not in keep.spans[0].text
    assert [(s.start_sample, s.end_sample) for s in keep.spans] == [
        (s.start_sample, s.end_sample) for s in hidden.spans
    ]


def test_empty_transcript_returns_empty_result():
    from voice2srt.subtitle.segmenter import segment_cues
    from voice2srt.text.punctuation import PunctuatedTranscript

    empty = PunctuatedTranscript(
        prefix_tokens=(),
        word_tokens=(),
        boundaries=(),
        units=(),
        keep_comma_period=True,
    )
    result = segment_cues(empty)
    assert result.spans == ()
    assert result.cues == ()
    assert result.reading_speed_warnings == ()
