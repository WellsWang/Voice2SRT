from __future__ import annotations

import logging

import pytest

from voice2srt.audio.vad import VadResult
from voice2srt.config import PauseConfig
from voice2srt.core.models import AlignedUnit
from voice2srt.subtitle.pauses import (
    VAD_UNAVAILABLE_WARNING,
    PauseCategory,
    classify_pause,
    classify_pauses,
)
from tests.text.helpers import make_units

pytestmark = pytest.mark.unit


class FakeVad:
    """Duck-typed VadResult for deterministic silence_ratio values."""

    def __init__(self, *, available=True, total_samples=100000, ratio=1.0, ratios=None):
        self.available = available
        self.total_samples = total_samples
        self.ratio = ratio
        self.ratios = dict(ratios or {})
        self.calls: list[tuple[int, int]] = []

    def silence_ratio(self, start_sample: int, end_sample: int) -> float:
        self.calls.append((start_sample, end_sample))
        return self.ratios.get((start_sample, end_sample), self.ratio)


def test_classify_pause_threshold_table():
    # Sentence: gap >= 0.65s and silence ratio >= 0.50.
    assert classify_pause(16000, 1.0) is PauseCategory.SENTENCE
    assert classify_pause(10400, 0.5) is PauseCategory.SENTENCE  # exactly 0.65s / 0.50 ratio
    assert classify_pause(16000, 0.49) is PauseCategory.NONE
    # Just under 0.65s falls into the clause range when silence is sufficient.
    assert classify_pause(10399, 1.0) is PauseCategory.CLAUSE
    assert classify_pause(10399, 0.49) is PauseCategory.NONE
    # Clause: 0.25s <= gap < 0.65s and silence ratio >= 0.50.
    assert classify_pause(6400, 0.9) is PauseCategory.CLAUSE  # 0.4s
    assert classify_pause(4000, 0.5) is PauseCategory.CLAUSE  # exactly 0.25s
    assert classify_pause(4000, 0.49) is PauseCategory.NONE
    # Short gap: no punctuation regardless of silence.
    assert classify_pause(1600, 1.0) is PauseCategory.NONE  # 0.1s
    assert classify_pause(0, 1.0) is PauseCategory.NONE
    # Protected boundary is always NONE.
    assert classify_pause(32000, 1.0, protected=True) is PauseCategory.NONE
    # VAD unavailable degrades to gap-only.
    assert classify_pause(16000, None, vad_available=False) is PauseCategory.SENTENCE
    assert classify_pause(6400, None, vad_available=False) is PauseCategory.CLAUSE
    assert classify_pause(1600, None, vad_available=False) is PauseCategory.NONE
    # Missing ratio with VAD marked available also degrades to gap-only.
    assert classify_pause(16000, None) is PauseCategory.SENTENCE
    # Custom thresholds.
    config = PauseConfig(sentence_s=1.0, clause_s=0.5, min_silence_ratio=0.8)
    assert classify_pause(16000, 0.9, config) is PauseCategory.SENTENCE
    assert classify_pause(16000, 0.7, config) is PauseCategory.NONE
    assert classify_pause(8000, 0.85, config) is PauseCategory.CLAUSE
    with pytest.raises(ValueError):
        classify_pause(-1, 1.0)
    with pytest.raises(TypeError):
        classify_pause(True, 1.0)  # type: ignore[arg-type]


def test_pause_fixture_1s_04s_01s():
    text = "你好世界"
    units = make_units(text, gaps=[16000, 6400, 1600], unit_samples=1000)
    vad = FakeVad(ratio=1.0, total_samples=units[-1].end_sample)
    analysis = classify_pauses(units, text, vad)
    assert analysis.vad_available is True
    assert analysis.warning is None
    assert analysis.categories == (
        PauseCategory.SENTENCE,
        PauseCategory.CLAUSE,
        PauseCategory.NONE,
    )
    b0, b1, b2 = analysis.boundaries
    assert b0.gap_samples == 16000 and b0.gap_s == pytest.approx(1.0)
    assert b1.gap_samples == 6400 and b1.gap_s == pytest.approx(0.4)
    assert b2.gap_samples == 1600 and b2.gap_s == pytest.approx(0.1)
    assert all(b.silence_ratio == 1.0 for b in analysis.boundaries)
    assert all(b.protected is False for b in analysis.boundaries)
    assert len(vad.calls) == 3
    assert vad.calls[0] == (units[0].end_sample, units[1].start_sample)


def test_pause_vad_low_silence_ratio_and_per_boundary_ratios():
    text = "你好世界"
    units = make_units(text, gaps=[16000, 6400, 1600], unit_samples=1000)
    ratios = {
        (units[0].end_sample, units[1].start_sample): 0.3,  # large gap but low silence
        (units[1].end_sample, units[2].start_sample): 0.8,  # clause gap, enough silence
    }
    vad = FakeVad(ratios=ratios, total_samples=units[-1].end_sample)
    analysis = classify_pauses(units, text, vad)
    assert analysis.categories == (
        PauseCategory.NONE,
        PauseCategory.CLAUSE,
        PauseCategory.NONE,
    )
    assert analysis.boundaries[0].silence_ratio == pytest.approx(0.3)
    assert "silence ratio" in analysis.boundaries[0].reason


def test_pause_protected_span_forces_none():
    text = "3.14"
    units = [
        AlignedUnit("3", 0, 1, 0, 1000),
        AlignedUnit("14", 2, 4, 25000, 26000),
    ]
    vad = FakeVad(ratio=1.0, total_samples=30000)
    analysis = classify_pauses(units, text, vad)
    assert analysis.categories == (PauseCategory.NONE,)
    assert analysis.boundaries[0].gap_s == pytest.approx(1.5)
    assert analysis.boundaries[0].protected is True
    assert "protected" in analysis.boundaries[0].reason

    # Abbreviation period is protected too.
    text2 = "Mr. Smith"
    units2 = make_units(text2, gaps=[40000], unit_samples=1000)
    analysis2 = classify_pauses(units2, text2, FakeVad(ratio=1.0, total_samples=50000))
    assert analysis2.boundaries[0].protected is True
    assert analysis2.categories == (PauseCategory.NONE,)


def test_pause_vad_unavailable_logs_warning_and_uses_gap_only(caplog):
    text = "你好世界"
    units = make_units(text, gaps=[16000, 6400, 1600], unit_samples=1000)
    with caplog.at_level(logging.WARNING):
        analysis = classify_pauses(units, text, None)
    assert analysis.vad_available is False
    assert analysis.warning == VAD_UNAVAILABLE_WARNING
    assert "VAD 不可用，按时间间隙断句" in caplog.text
    assert analysis.categories == (
        PauseCategory.SENTENCE,
        PauseCategory.CLAUSE,
        PauseCategory.NONE,
    )
    assert all(b.silence_ratio is None for b in analysis.boundaries)
    assert all("VAD unavailable" in b.reason for b in analysis.boundaries)

    caplog.clear()
    unavailable = VadResult.unavailable(units[-1].end_sample, "model missing")
    with caplog.at_level(logging.WARNING):
        analysis2 = classify_pauses(units, text, unavailable)
    assert analysis2.vad_available is False
    assert analysis2.warning == VAD_UNAVAILABLE_WARNING
    assert "VAD 不可用，按时间间隙断句" in caplog.text
    assert analysis2.categories == analysis.categories


def test_pause_custom_config_and_edge_cases():
    text = "你好"
    units = make_units(text, gaps=[8000], unit_samples=1000)  # 0.5s gap
    vad = FakeVad(ratio=0.9, total_samples=units[-1].end_sample)
    # Default: 0.5s -> CLAUSE.
    assert classify_pauses(units, text, vad).categories == (PauseCategory.CLAUSE,)
    # Custom thresholds: 0.5s gap becomes sentence when sentence_s lowered/raised accordingly.
    assert classify_pauses(
        units, text, vad, config=PauseConfig(sentence_s=0.5, clause_s=0.25)
    ).categories == (PauseCategory.SENTENCE,)
    assert classify_pauses(
        units,
        text,
        vad,
        config=PauseConfig(sentence_s=0.8, clause_s=0.6),
    ).categories == (PauseCategory.NONE,)

    # Zero/one unit has no boundaries.
    analysis_empty = classify_pauses([], "", vad)
    assert analysis_empty.boundaries == ()
    single = make_units("你")
    assert classify_pauses(single, "你", vad).boundaries == ()

    # Overlapping units raise.
    overlapping = [
        AlignedUnit("你", 0, 1, 0, 2000),
        AlignedUnit("好", 1, 2, 1000, 3000),
    ]
    with pytest.raises(ValueError, match="时间重叠"):
        classify_pauses(overlapping, "你好", vad)

    # Clamping to VAD total_samples for ratio lookups.
    clipped_vad = FakeVad(ratio=0.9, total_samples=1500)
    units3 = make_units("你好", gaps=[16000], unit_samples=1000)  # end 1000, next start 17000
    analysis3 = classify_pauses(units3, "你好", clipped_vad)
    assert clipped_vad.calls == [(1000, 1500)]
    assert analysis3.categories == (PauseCategory.SENTENCE,)
