from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from voice2srt.audio.chunk_planner import (
    CHUNK_OVERLAP_SAMPLES,
    AudioChunk,
    dedupe_units_by_chunk_ownership,
    local_to_global_units,
    merge_chunk_units,
    plan_chunks,
)
from voice2srt.audio.vad import SpeechSegment, VadResult
from voice2srt.config import SAMPLE_RATE, ChunkingConfig, VadConfig
from voice2srt.core.models import AlignedUnit
from tests.audio.helpers import FULL_VAD_CONFIG, make_vad_from_intervals, vad_from_frame_flags

pytestmark = pytest.mark.unit

TARGET = 30 * SAMPLE_RATE
MAX = 60 * SAMPLE_RATE


def _samples(seconds: float) -> int:
    return int(round(seconds * SAMPLE_RATE))


def _speech_vad(total_seconds: float, intervals_seconds: Sequence[tuple[float, float]]) -> tuple[int, VadResult]:
    total = _samples(total_seconds)
    intervals = [(_samples(a), _samples(b)) for a, b in intervals_seconds]
    return total, make_vad_from_intervals(intervals, total)


def _continuous_vad(total: int) -> VadResult:
    return vad_from_frame_flags([True] * ((total + 511) // 512), total)


def _assert_chunk_invariants(chunks: Sequence[AudioChunk], total: int, *, max_samples: int = MAX) -> None:
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    # Ownership ranges tile [0, total) without gaps or overlaps.
    assert chunks[0].owned_start_sample == 0
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.owned_end_sample == current.owned_start_sample
    assert chunks[-1].owned_end_sample == total
    for chunk in chunks:
        assert 0 <= chunk.start_sample < chunk.end_sample <= total
        assert chunk.start_sample <= chunk.owned_start_sample < chunk.owned_end_sample <= chunk.end_sample
        assert chunk.length_samples <= max_samples


# ---------------------------------------------------------------------------
# Normal path: gaps, target preference, pause preservation
# ---------------------------------------------------------------------------


def test_short_audio_is_one_full_chunk():
    total = _samples(10.0)
    _, vad = _speech_vad(10.0, [(1.0, 5.0)])
    pcm = np.arange(total, dtype=np.float32)
    chunks = plan_chunks(total, vad, pcm=pcm)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk == AudioChunk(0, 0, total, 0, total)
    assert chunk.has_overlap is False
    assert chunk.overlap_before_samples == 0
    assert chunk.overlap_after_samples == 0
    assert chunk.owned_length_samples == total
    sliced = chunk.slice_pcm(pcm)
    assert sliced.dtype == np.float32
    assert np.array_equal(sliced, pcm)


def test_cut_lands_in_silent_gap_and_chunks_are_contiguous():
    total, vad = _speech_vad(50.0, [(1.0, 20.0), (22.0, 48.0)])
    segments = vad.speech_segments
    assert len(segments) == 2
    gap_start, gap_end = segments[0].end_sample, segments[1].start_sample
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 2
    cut = chunks[0].end_sample
    assert chunks[1].start_sample == cut
    assert gap_start <= cut <= gap_end  # boundary lies in the non-speech gap
    assert chunks[0].owned_end_sample == cut == chunks[1].owned_start_sample
    assert chunks[0].has_overlap is False and chunks[1].has_overlap is False
    assert chunks[1].end_sample == total
    assert not any(chunk.owned_start_sample < s.start_sample < chunk.owned_end_sample < s.end_sample for chunk in chunks for s in segments)


def test_internal_pause_stays_inside_chunk_at_original_sample(tmp_path):
    # 1-10 s speech, 10-12 s pause, 12-22 s speech, 22-24 s gap, 24-38 s speech, total 45 s.
    total, vad = _speech_vad(
        45.0,
        [(1.0, 10.0), (12.0, 22.0), (24.0, 38.0)],
    )
    segments = vad.speech_segments
    assert len(segments) == 3
    # Build PCM where speech regions are 0.5 and all pauses/silence are 0.
    pcm = np.zeros(total, dtype=np.float32)
    for segment in segments:
        pcm[segment.start_sample : segment.end_sample] = 0.5
    chunks = plan_chunks(total, vad, pcm=pcm)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 2
    cut = chunks[0].end_sample
    # Cut is in the gap after the second segment (closer to target than the first).
    assert segments[1].end_sample <= cut <= segments[2].start_sample
    # The short pause between segment 0 and 1 stays inside chunk 0 at its
    # original global sample position (visible as zeros in the slice).
    internal_pause_start, internal_pause_end = segments[0].end_sample, segments[1].start_sample
    assert chunks[0].start_sample <= internal_pause_start < internal_pause_end <= chunks[0].end_sample
    sliced = chunks[0].slice_pcm(pcm)
    local_start = internal_pause_start - chunks[0].start_sample
    local_end = internal_pause_end - chunks[0].start_sample
    assert np.all(sliced[local_start:local_end] == 0.0)
    assert np.all(sliced[0 : segments[0].start_sample - chunks[0].start_sample] == 0.0)
    # Global sample alignment: chunk offset + local index == global index.
    marker_global = (segments[2].start_sample + segments[2].end_sample) // 2
    marker_chunk = chunks[1]
    assert marker_chunk.start_sample <= marker_global < marker_chunk.end_sample
    assert marker_chunk.slice_pcm(pcm)[marker_global - marker_chunk.start_sample] == pytest.approx(0.5)
    assert np.all(chunks[1].slice_pcm(pcm)[: marker_global - marker_chunk.start_sample] >= 0.0)


def test_long_pause_near_target_wins_over_slightly_closer_short_gap():
    # Gap A center ~29.9 s (0.2 s); gap B center ~31.8 s (3 s). Both within 2 s
    # of target, so the longer pause wins.
    total, vad = _speech_vad(
        56.0,
        [(0.0, 29.8), (30.0, 30.3), (33.3, 55.0)],
    )
    segments = vad.speech_segments
    assert len(segments) == 3
    gap_a = (segments[0].end_sample, segments[1].start_sample)
    gap_b = (segments[1].end_sample, segments[2].start_sample)
    assert (gap_b[1] - gap_b[0]) > (gap_a[1] - gap_a[0])
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 2
    cut = chunks[0].end_sample
    assert gap_b[0] <= cut <= gap_b[1]
    assert not (gap_a[0] <= cut <= gap_a[1])


def test_multiple_chunks_respect_target_and_max():
    total, vad = _speech_vad(
        110.0,
        [(1.0, 25.0), (27.0, 50.0), (53.0, 75.0), (78.0, 105.0)],
    )
    segments = vad.speech_segments
    assert len(segments) == 4
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 4
    gaps = [(segments[i].end_sample, segments[i + 1].start_sample) for i in range(3)]
    cuts = [chunk.owned_end_sample for chunk in chunks[:-1]]
    assert cuts == [chunk.start_sample for chunk in chunks[1:]]
    for cut in cuts:
        assert any(gs <= cut <= ge for gs, ge in gaps)
    # No speech segment is split or straddles a cut.
    for segment in segments:
        owning = [c for c in chunks if c.owned_start_sample <= segment.start_sample < c.owned_end_sample]
        assert len(owning) == 1
        assert segment.end_sample <= owning[0].owned_end_sample
    assert all(chunk.owned_length_samples <= TARGET for chunk in chunks[:-1])
    assert chunks[-1].end_sample == total


def test_leading_silence_is_cut_before_speech_when_over_max():
    # 50 s leading silence + 18 s speech + 2 s trailing = 70 s; leading chunk must be <= 60 s.
    total, vad = _speech_vad(70.0, [(50.0, 68.0)])
    segment = vad.speech_segments[0]
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 2
    cut = chunks[0].end_sample
    assert cut <= segment.start_sample
    assert chunks[0].length_samples <= MAX
    assert chunks[1].start_sample == cut
    assert chunks[1].owned_start_sample == cut
    assert chunk_speech_covered(chunks, segment)


def chunk_speech_covered(chunks: Sequence[AudioChunk], segment: SpeechSegment) -> bool:
    return any(
        chunk.start_sample <= segment.start_sample and segment.end_sample <= chunk.end_sample
        for chunk in chunks
    )


def test_trailing_silence_is_trimmed_when_full_span_exceeds_max():
    total, vad = _speech_vad(90.0, [(0.0, 40.0)])
    chunks = plan_chunks(total, vad)
    assert len(chunks) == 1
    chunk = chunks[0]
    # 40 s speech + 50 s trailing silence would exceed the 60 s hard limit.
    assert chunk.start_sample == 0
    assert chunk.end_sample == vad.speech_segments[0].end_sample
    assert chunk.end_sample < total
    assert chunk.length_samples <= MAX


def test_hand_built_overlapping_segments_are_merged_defensively():
    total = _samples(40.0)
    config = FULL_VAD_CONFIG
    probs = [0.1] * ((total + 511) // 512)
    result = VadResult.from_probs(probs, total, config)
    # Override speech_segments via dataclasses.replace with overlapping ranges.
    from dataclasses import replace

    custom = replace(
        result,
        speech_segments=(SpeechSegment(_samples(1), _samples(15)), SpeechSegment(_samples(12), _samples(25))),
    )
    chunks = plan_chunks(total, custom)
    _assert_chunk_invariants(chunks, total)
    assert all(not (c.start_sample < _samples(12) < c.end_sample and c.end_sample < _samples(25)) for c in chunks)


# ---------------------------------------------------------------------------
# Continuous speech > max: energy fallback with 1 s overlap on each side
# ---------------------------------------------------------------------------


def test_continuous_speech_over_max_without_pcm_uses_target_and_overlap():
    total = _samples(70.0)
    vad = _continuous_vad(total)
    assert len(vad.speech_segments) == 1
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 2
    first, second = chunks
    cut = first.owned_end_sample
    assert cut == TARGET  # desired target when no PCM energy data is given
    assert first.owned_start_sample == 0 and first.owned_end_sample == cut
    assert second.owned_start_sample == cut and second.owned_end_sample == total
    # Each side carries 1 s of overlap past/before the cut.
    assert first.end_sample == cut + CHUNK_OVERLAP_SAMPLES
    assert second.start_sample == cut - CHUNK_OVERLAP_SAMPLES
    assert first.overlap_after_samples == CHUNK_OVERLAP_SAMPLES
    assert first.overlap_before_samples == 0
    assert second.overlap_before_samples == CHUNK_OVERLAP_SAMPLES
    assert second.overlap_after_samples == 0
    assert first.end_sample - second.start_sample == 2 * CHUNK_OVERLAP_SAMPLES
    assert first.length_samples <= MAX and second.length_samples <= MAX
    assert second.end_sample == total


def test_continuous_90s_speech_picks_lowest_energy_window_and_respects_max():
    total = _samples(90.0)
    vad = _continuous_vad(total)
    pcm = np.full(total, 0.25, dtype=np.float32)
    dip_start, dip_end = _samples(28.2), _samples(28.8)
    pcm[dip_start:dip_end] = 0.0  # quiet 0.6 s region inside the +/-2 s search window
    chunks = plan_chunks(total, vad, pcm=pcm)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 3
    first_cut = chunks[0].owned_end_sample
    second_cut = chunks[1].owned_end_sample
    # First cut near target (30 s) in/near the low-energy dip around 28.5 s.
    assert abs(first_cut - TARGET) <= 2 * SAMPLE_RATE
    assert dip_start + 800 - 160 <= first_cut <= dip_end - 800 + 160
    # Second cut near target from the first cut.
    assert abs((second_cut - first_cut) - TARGET) <= 2 * SAMPLE_RATE + 160
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.has_overlap and current.has_overlap
        assert previous.owned_end_sample == current.owned_start_sample
        assert previous.end_sample == previous.owned_end_sample + CHUNK_OVERLAP_SAMPLES
        assert current.start_sample == current.owned_start_sample - CHUNK_OVERLAP_SAMPLES
        assert previous.end_sample - current.start_sample == 2 * CHUNK_OVERLAP_SAMPLES
    for chunk in chunks:
        assert chunk.length_samples <= MAX
    # Slices are exact copies of the global PCM.
    for chunk in chunks:
        assert np.array_equal(chunk.slice_pcm(pcm), pcm[chunk.start_sample : chunk.end_sample])
    # Overlap region around first cut contains the quiet dip in both chunks.
    assert chunks[0].slice_pcm(pcm)[dip_start - chunks[0].start_sample : dip_end - chunks[0].start_sample].max() == 0.0
    assert chunks[1].slice_pcm(pcm)[dip_start - chunks[1].start_sample : dip_end - chunks[1].start_sample].max() == 0.0


def test_continuous_speech_longer_than_two_max_still_bounded():
    total = _samples(150.0)
    vad = _continuous_vad(total)
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) >= 4
    assert all(chunk.length_samples <= MAX for chunk in chunks)
    # Coverage of owned regions is contiguous and complete.
    assert sum(chunk.owned_length_samples for chunk in chunks) == total


# ---------------------------------------------------------------------------
# Degraded VAD / unavailable VAD
# ---------------------------------------------------------------------------


def test_unavailable_vad_degrades_to_continuous_energy_split():
    total = _samples(90.0)
    vad = VadResult.unavailable(total, "model missing")
    pcm = np.full(total, 0.2, dtype=np.float32)
    dip_start, dip_end = _samples(29.0), _samples(29.6)
    pcm[dip_start:dip_end] = 0.0
    chunks = plan_chunks(total, vad, pcm=pcm)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 3
    first_cut = chunks[0].owned_end_sample
    assert dip_start <= first_cut <= dip_end
    assert all(chunk.length_samples <= MAX for chunk in chunks)
    assert all(chunk.has_overlap for chunk in chunks)


def test_unavailable_vad_short_audio_is_single_chunk():
    total = _samples(10.0)
    chunks = plan_chunks(total, VadResult.unavailable(total), pcm=np.zeros(total, dtype=np.float32))
    assert chunks == [AudioChunk(0, 0, total, 0, total)]


def test_silence_only_vad_is_split_safely():
    total = _samples(70.0)
    vad = vad_from_frame_flags([False] * ((total + 511) // 512), total)
    assert vad.speech_segments == ()
    chunks = plan_chunks(total, vad)
    _assert_chunk_invariants(chunks, total)
    assert len(chunks) == 2
    assert all(chunk.length_samples <= MAX for chunk in chunks)


def test_custom_chunking_config_is_respected():
    total = _samples(50.0)
    vad = _continuous_vad(total)
    config = ChunkingConfig(target_s=10.0, max_s=20.0)
    chunks = plan_chunks(total, vad, chunking=config)
    _assert_chunk_invariants(chunks, total, max_samples=_samples(20.0))
    assert len(chunks) >= 3
    assert all(chunk.length_samples <= _samples(20.0) for chunk in chunks)
    assert abs(chunks[0].owned_end_sample - _samples(10.0)) <= 160


def test_plan_chunks_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        plan_chunks(0, None)
    with pytest.raises(TypeError):
        plan_chunks(True, None)  # type: ignore[arg-type]
    vad_mismatch = VadResult.unavailable(1000)
    with pytest.raises(ValueError):
        plan_chunks(2000, vad_mismatch)


# ---------------------------------------------------------------------------
# Chunk validation and overlap unit ownership / deduplication
# ---------------------------------------------------------------------------


def test_audio_chunk_validation_and_properties():
    chunk = AudioChunk(0, 10, 50, 20, 40)
    assert chunk.length_samples == 40
    assert chunk.owned_length_samples == 20
    assert chunk.overlap_before_samples == 10
    assert chunk.overlap_after_samples == 10
    assert chunk.has_overlap is True
    with pytest.raises(ValueError):
        AudioChunk(0, 10, 10, 10, 10)
    with pytest.raises(ValueError):
        AudioChunk(0, 10, 50, 5, 40)
    with pytest.raises(ValueError):
        AudioChunk(0, 10, 50, 20, 60)
    with pytest.raises(ValueError):
        AudioChunk(0, 10, 50, 20, 20)
    with pytest.raises(TypeError):
        AudioChunk(0, 0.0, 50, 0, 50)  # type: ignore[arg-type]


def _unit(text: str, start: int, end: int, char_start: int = 0, char_end: int = 1) -> AlignedUnit:
    return AlignedUnit(
        text=text,
        char_start=char_start,
        char_end=char_end,
        start_sample=start,
        end_sample=end,
        confidence=0.9,
    )


def test_overlap_units_use_midpoint_ownership_and_deduplicate():
    cut = 100_000
    total = 200_000
    left = AudioChunk(0, start_sample=0, end_sample=cut + 16000, owned_start_sample=0, owned_end_sample=cut)
    right = AudioChunk(1, start_sample=cut - 16000, end_sample=total, owned_start_sample=cut, owned_end_sample=total)

    # Track duplicate units in the 2 s overlap region [cut-16000, cut+16000).
    left_local = [
        _unit("left", 1000, 2000),
        _unit("overlap-left", cut - 10000, cut - 5000),  # midpoint < cut -> kept by left
        _unit("boundary-left-dup", cut - 100, cut + 100),  # midpoint == cut -> right owns it
        _unit("zero-left-dup", cut, cut),  # zero-duration at cut midpoint -> right owns it
    ]
    right_offset = right.start_sample
    right_local = [
        _unit("overlap-right-dup", (cut - 10000) - right_offset, (cut - 5000) - right_offset),
        _unit("boundary", (cut - 100) - right_offset, (cut + 100) - right_offset),  # kept (midpoint == cut)
        _unit("zero", cut - right_offset, cut - right_offset),  # kept (zero duration at cut)
        _unit("after", (cut + 2000) - right_offset, (cut + 4000) - right_offset),
        _unit("end", total - right_offset, total - right_offset, char_start=5, char_end=6),  # last chunk includes end
    ]
    merged = merge_chunk_units([left, right], {0: left_local, 1: right_local})
    texts = [unit.text for unit in merged]
    assert texts == ["left", "overlap-left", "boundary", "zero", "after", "end"]
    # No duplicate overlap copies survive.
    assert "overlap-right-dup" not in texts
    assert "overlap-left" in texts and "boundary-left-dup" not in texts
    assert "zero-left-dup" not in texts
    # Global sample offsets are applied correctly.
    by_text = {unit.text: unit for unit in merged}
    assert (by_text["left"].start_sample, by_text["left"].end_sample) == (1000, 2000)
    assert (by_text["overlap-left"].start_sample, by_text["overlap-left"].end_sample) == (cut - 10000, cut - 5000)
    assert by_text["overlap-left"].confidence == pytest.approx(0.9)
    assert (by_text["boundary"].start_sample, by_text["boundary"].end_sample) == (cut - 100, cut + 100)
    assert (by_text["zero"].start_sample, by_text["zero"].end_sample) == (cut, cut)
    assert (by_text["after"].start_sample, by_text["after"].end_sample) == (cut + 2000, cut + 4000)
    assert (by_text["end"].start_sample, by_text["end"].end_sample) == (total, total)
    assert (by_text["end"].char_start, by_text["end"].char_end) == (5, 6)
    assert [u.start_sample for u in merged] == sorted(u.start_sample for u in merged)


def test_local_to_global_and_global_ownership_helpers():
    chunk = AudioChunk(3, start_sample=16000, end_sample=32000, owned_start_sample=16000, owned_end_sample=32000)
    converted = local_to_global_units(chunk, [_unit("a", 0, 512), _unit("b", 512, 512)])
    assert [(u.text, u.start_sample, u.end_sample) for u in converted] == [("a", 16000, 16512), ("b", 16512, 16512)]
    with pytest.raises(ValueError, match="超出分块"):
        local_to_global_units(chunk, [_unit("bad", 0, 16001)])

    # Direct ownership filtering on already-global units.
    global_units = {
        3: [converted[0], _unit("late", 33000, 33001)],
    }
    kept = dedupe_units_by_chunk_ownership([chunk], global_units)
    assert [u.text for u in kept] == ["a"]
    assert dedupe_units_by_chunk_ownership([], global_units) == []


def test_merge_chunk_units_normal_non_overlap_chunks_boundary_assignment():
    total = 50_000
    cut = 20_000
    first = AudioChunk(0, 0, cut, 0, cut)
    second = AudioChunk(1, cut, total, cut, total)
    merged = merge_chunk_units(
        [first, second],
        {
            0: [
                _unit("before", cut - 100, cut),
                _unit("zero-left", cut, cut),  # global zero-duration at cut -> right chunk owns it
            ],
            1: [
                _unit("zero-right", 0, 0),  # global zero-duration at cut -> kept
                _unit("cross-right", 0, 20),  # global [cut, cut+20]
                _unit("end-dup", total - cut, total - cut),  # global total zero-duration, kept as last
            ],
        },
    )
    # Midpoint == cut belongs to chunk 1, so chunk 0's zero-duration copy is dropped.
    texts = [unit.text for unit in merged]
    assert texts == ["before", "zero-right", "cross-right", "end-dup"]
    assert merged[1].start_sample == cut
    assert merged[1].end_sample == cut
