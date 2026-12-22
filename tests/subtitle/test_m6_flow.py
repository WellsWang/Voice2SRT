from __future__ import annotations

import logging

import pytest

from voice2srt.config import LayoutConfig
from voice2srt.subtitle.pauses import PauseCategory, classify_pauses
from voice2srt.subtitle.segmenter import segment_cues
from voice2srt.subtitle.srt import validate_cues, samples_to_ms
from voice2srt.text.punctuation import rebuild_punctuation
from voice2srt.text.tokens import scan_text
from tests.text.helpers import make_units

pytestmark = pytest.mark.unit


class FakeVad:
    def __init__(self, ratio=1.0, total_samples=100000):
        self.available = True
        self.total_samples = total_samples
        self.ratio = ratio

    def silence_ratio(self, start_sample, end_sample):
        return self.ratio


def run_flow(text, *, gaps, keep=True, vad=None, pause_config=None, layout=None, unit_samples=1000):
    units = make_units(text, gaps=gaps, unit_samples=unit_samples)
    scanned = scan_text(text, units)
    pauses = classify_pauses(
        units,
        text,
        vad,
        config=pause_config,
        protected_spans=scanned.protected_spans,
    )
    transcript = rebuild_punctuation(scanned, pauses, keep_comma_period=keep)
    total_samples = units[-1].end_sample
    result = segment_cues(transcript, layout, total_samples=total_samples)
    return units, pauses, transcript, result


def test_full_m6_flow_sentence_clause_none_and_toggle():
    text = "今天，我们去公园。你呢？"
    # 9 words: 今 天 我 们 去 公 园 你 呢
    gaps = [0, 6400, 0, 0, 0, 0, 16000, 0]
    vad = FakeVad(ratio=1.0)
    layout = LayoutConfig()
    units, pauses, transcript, keep_result = run_flow(
        text, gaps=gaps, keep=True, vad=vad, layout=layout
    )
    assert pauses.categories == (
        PauseCategory.NONE,
        PauseCategory.CLAUSE,
        PauseCategory.NONE,
        PauseCategory.NONE,
        PauseCategory.NONE,
        PauseCategory.NONE,
        PauseCategory.SENTENCE,
        PauseCategory.NONE,
    )
    assert transcript.text == "今天，我们去公园。你呢？"
    assert [span.text for span in keep_result.spans] == ["今天，", "我们去公园。", "你呢？"]
    assert units[-1].end_sample == 31400
    validate_cues(keep_result.cues, samples_to_ms(31400))

    _u2, _p2, hidden_transcript, hidden = run_flow(text, gaps=gaps, keep=False, vad=vad, layout=layout)
    assert hidden_transcript.text == "今天我们去公园你呢？"
    assert [span.text for span in hidden.spans] == ["今天", "我们去公园", "你呢？"]
    assert [(c.start_ms, c.end_ms) for c in hidden.cues] == [
        (c.start_ms, c.end_ms) for c in keep_result.cues
    ]
    assert len(hidden.cues) == 3


def test_full_m6_flow_vad_unavailable_degrades_gap_only(caplog):
    text = "甲乙丙丁"
    units_gaps = [16000, 6400, 1600]  # 1.0s / 0.4s / 0.1s
    with caplog.at_level(logging.WARNING):
        _units, pauses, transcript, result = run_flow(
            text, gaps=units_gaps, keep=True, vad=None
        )
    assert "VAD 不可用，按时间间隙断句" in caplog.text
    assert pauses.vad_available is False
    assert pauses.categories == (
        PauseCategory.SENTENCE,
        PauseCategory.CLAUSE,
        PauseCategory.NONE,
    )
    assert transcript.text == "甲。乙，丙丁"
    assert [span.text for span in result.spans] == ["甲。", "乙，", "丙丁"]


def test_full_m6_flow_low_silence_ratio_suppresses_punctuation():
    text = "甲乙丙丁"
    gaps = [16000, 6400, 1600]
    vad = FakeVad(ratio=0.2)  # below 0.50 everywhere
    _units, pauses, transcript, result = run_flow(text, gaps=gaps, keep=True, vad=vad)
    assert pauses.categories == (PauseCategory.NONE, PauseCategory.NONE, PauseCategory.NONE)
    assert transcript.text == "甲乙丙丁"
    assert len(result.spans) == 1
    assert result.spans[0].text == "甲乙丙丁"


def test_full_m6_flow_protected_decimal_keeps_internal_dot():
    text = "3.14"
    units = make_units(text, spans=[(0, 1), (2, 4)], gaps=[40000], unit_samples=2000)
    scanned = scan_text(text, units)
    pauses = classify_pauses(
        units,
        text,
        FakeVad(ratio=1.0, total_samples=50000),
        protected_spans=scanned.protected_spans,
    )
    assert pauses.categories == (PauseCategory.NONE,)
    transcript = rebuild_punctuation(scanned, pauses, keep_comma_period=True)
    result = segment_cues(transcript, LayoutConfig(), total_samples=units[-1].end_sample)
    assert transcript.text == "3.14"
    assert [span.text for span in result.spans] == ["3.14"]
    # Toggle off: protected decimal dot stays.
    transcript2 = rebuild_punctuation(scanned, pauses, keep_comma_period=False)
    result2 = segment_cues(transcript2, LayoutConfig(), total_samples=units[-1].end_sample)
    assert transcript2.text == "3.14"
    assert [span.text for span in result2.spans] == ["3.14"]
