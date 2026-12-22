from __future__ import annotations

import logging
import threading

import numpy as np
import pytest

from voice2srt.audio.vad import (
    VAD_CONTEXT_SIZE,
    VAD_FRAME_SIZE,
    SpeechSegment,
    SileroVad,
    VadResult,
    bundled_vad_model_path,
    segments_from_speech_mask,
    smooth_probabilities,
)
from voice2srt.config import VadConfig
from voice2srt.core.errors import ProcessingCancelled
from tests.audio.helpers import FULL_VAD_CONFIG, vad_from_frame_flags

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# VadResult pure logic
# ---------------------------------------------------------------------------


def test_smooth_probabilities_window_and_edges():
    assert smooth_probabilities([0.1, 0.9, 0.2], 1) == pytest.approx((0.1, 0.9, 0.2))
    # Window 3: centered average, shrinking at both edges.
    result = smooth_probabilities([1.0, 0.0, 0.0, 0.0, 1.0], 3)
    assert result == pytest.approx((0.5, 1 / 3, 0.0, 1 / 3, 0.5))
    assert smooth_probabilities([], 5) == ()
    with pytest.raises(ValueError):
        smooth_probabilities([0.5, float("nan")], 3)


def test_smooth_probabilities_clamps_out_of_range():
    assert smooth_probabilities([-1.0, 2.0], 1) == (0.0, 1.0)


def test_vad_result_from_probs_mask_segments_and_ratios():
    total = 10 * VAD_FRAME_SIZE  # 5120 samples, 10 full frames
    probs = [0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.9]
    result = VadResult.from_probs(probs, total, FULL_VAD_CONFIG)
    assert result.available is True
    assert result.total_samples == total
    assert result.frame_count == 10
    assert result.smoothed_probs == pytest.approx(tuple(probs))
    assert result.silence_mask == tuple(p < 0.5 for p in probs)
    assert result.speech_segments == (
        SpeechSegment(512, 1536),  # frames 1-2
        SpeechSegment(6 * 512, 7 * 512),  # frame 6
        SpeechSegment(9 * 512, total),  # frame 9
    )

    # Whole-frame intervals count silent frames / total frames.
    assert result.silence_ratio(0, 2 * VAD_FRAME_SIZE) == pytest.approx(0.5)
    assert result.silence_ratio(512, 1536) == pytest.approx(0.0)
    assert result.silence_ratio(1536, 5 * VAD_FRAME_SIZE) == pytest.approx(1.0)
    # Interval shorter than one frame uses that frame's silence probability.
    assert result.silence_ratio(0, 100) == pytest.approx(0.9)
    assert result.silence_ratio(600, 700) == pytest.approx(1.0 - 0.9)
    # Empty interval returns 0.0 rather than dividing by zero.
    assert result.silence_ratio(700, 700) == 0.0


def test_vad_result_partial_last_frame_and_validation():
    total = 2 * VAD_FRAME_SIZE + 100
    result = vad_from_frame_flags([True, True, True], total)
    assert result.frame_count == 3
    assert result.speech_segments == (SpeechSegment(0, total),)
    # Interval shorter than a frame near the end uses the last frame's probability.
    assert result.silence_ratio(total - 50, total) == pytest.approx(0.1)

    with pytest.raises(ValueError, match="帧概率数量"):
        VadResult.from_probs([0.1], 2 * VAD_FRAME_SIZE, FULL_VAD_CONFIG)
    with pytest.raises(ValueError, match="有限"):
        VadResult.from_probs([float("inf")], VAD_FRAME_SIZE, FULL_VAD_CONFIG)
    with pytest.raises(ValueError):
        VadResult.from_probs([], -1, FULL_VAD_CONFIG)
    with pytest.raises(ValueError):
        VadResult.from_probs([0.1], VAD_FRAME_SIZE, FULL_VAD_CONFIG, frame_size=256)
    with pytest.raises(ValueError):
        result.silence_ratio(-1, 100)
    with pytest.raises(ValueError):
        result.silence_ratio(100, 50)
    with pytest.raises(ValueError):
        result.silence_ratio(0, total + 1)
    with pytest.raises(TypeError):
        result.silence_ratio(0.0, 100)  # type: ignore[arg-type]


def test_silence_mask_uses_smoothed_probabilities():
    # Raw spike 1.0 is smoothed down below threshold with a 3-frame window.
    config = VadConfig(threshold=0.5, smoothing_window_frames=3, min_speech_ms=0, min_silence_ms=0)
    result = VadResult.from_probs([0.0, 1.0, 0.0], 3 * VAD_FRAME_SIZE, config)
    assert result.smoothed_probs == pytest.approx((0.5, 1 / 3, 0.5))
    assert result.silence_mask == (False, True, False)
    # Smoothing preserved the raw probabilities.
    assert result.frame_probs == (0.0, 1.0, 0.0)
    # Short interval uses smoothed probability: 1 - 1/3.
    assert result.silence_ratio(600, 700) == pytest.approx(2 / 3)


def test_segments_from_speech_mask_merges_and_filters():
    # frames: speech 0-2, gap 1 (frame 2), speech 3-5
    mask = [True, True, False, True, True, False, True, True, True, True]
    # min_silence_frames=1 merges gaps of 0 frames only; gap 1 stays separate.
    segments = segments_from_speech_mask(
        mask,
        frame_size=512,
        total_samples=10 * 512,
        min_speech_frames=1,
        min_silence_frames=1,
    )
    assert segments == (
        SpeechSegment(0, 2 * 512),
        SpeechSegment(3 * 512, 5 * 512),
        SpeechSegment(6 * 512, 10 * 512),
    )
    # min_silence_frames=2 merges every 1-frame gap, cascading into one run.
    merged = segments_from_speech_mask(
        mask,
        frame_size=512,
        total_samples=10 * 512,
        min_speech_frames=1,
        min_silence_frames=2,
    )
    assert merged == (SpeechSegment(0, 10 * 512),)
    # A gap exactly at the threshold (2 frames) is not merged.
    split_mask = [True, True, False, False, True, True]
    split = segments_from_speech_mask(
        split_mask,
        frame_size=512,
        total_samples=6 * 512,
        min_speech_frames=1,
        min_silence_frames=2,
    )
    assert split == (SpeechSegment(0, 2 * 512), SpeechSegment(4 * 512, 6 * 512))
    # min_speech_frames=2 drops single-frame runs; 6-9 survives.
    filtered = segments_from_speech_mask(
        [False, True, False, True, True, False],
        frame_size=512,
        total_samples=6 * 512,
        min_speech_frames=2,
        min_silence_frames=0,
    )
    assert filtered == (SpeechSegment(3 * 512, 5 * 512),)
    assert segments_from_speech_mask([], frame_size=512, total_samples=0, min_speech_frames=0, min_silence_frames=0) == ()


def test_vad_config_duration_rounding_to_frames():
    # Isolate duration rounding: no smoothing, 250 ms = ceil(7.8125) = 8 frames,
    # 100 ms = ceil(3.125) = 4 frames.
    config = VadConfig(
        threshold=0.5,
        smoothing_window_frames=1,
        min_speech_ms=250,
        min_silence_ms=100,
    )
    total = 7 * VAD_FRAME_SIZE
    probs = [0.1] * 7
    probs[1:5] = [0.9] * 4  # 4 frames = 128 ms < 250 ms -> dropped
    result = VadResult.from_probs(probs, total, config)
    assert result.speech_segments == ()
    # 8 frames = 256 ms survives min_speech.
    probs_long = [0.1] * 10
    probs_long[1:9] = [0.9] * 8
    result_long = VadResult.from_probs(probs_long, 10 * VAD_FRAME_SIZE, config)
    assert result_long.speech_segments == (SpeechSegment(1 * 512, 9 * 512),)
    # A 3-frame (96 ms) gap is shorter than 100 ms -> merged; 4-frame stays split.
    close = [0.9] * 8 + [0.1] * 3 + [0.9] * 8
    merged = VadResult.from_probs(close, 19 * VAD_FRAME_SIZE, config)
    assert merged.speech_segments == (SpeechSegment(0, 19 * 512),)
    apart = [0.9] * 8 + [0.1] * 4 + [0.9] * 8
    split = VadResult.from_probs(apart, 20 * VAD_FRAME_SIZE, config)
    assert split.speech_segments == (
        SpeechSegment(0, 8 * 512),
        SpeechSegment(12 * 512, 20 * 512),
    )


def test_unavailable_result_is_inert():
    result = VadResult.unavailable(10000, "model missing")
    assert result.available is False
    assert result.error == "model missing"
    assert result.frame_probs == ()
    assert result.speech_segments == ()
    assert result.silence_ratio(0, 1000) == 0.0
    with pytest.raises(ValueError):
        VadResult(available=False, total_samples=1000, frame_probs=(0.1,))
    with pytest.raises(ValueError):
        VadResult(available=True, total_samples=1000, frame_probs=(0.1,), smoothed_probs=(), silence_mask=())


# ---------------------------------------------------------------------------
# SileroVad wrapper with a fake ONNX session
# ---------------------------------------------------------------------------


class FakeSession:
    def __init__(self, probabilities, *, fail_at=None, on_call=None):
        self.probabilities = list(probabilities)
        self.fail_at = fail_at
        self.on_call = on_call
        self.calls = []

    def run(self, output_names, feed):
        index = len(self.calls)
        self.calls.append(
            {
                "input": np.array(feed["input"], copy=True),
                "state": np.array(feed["state"], copy=True),
                "sr": int(feed["sr"]),
            }
        )
        if self.on_call is not None:
            self.on_call(index)
        if self.fail_at is not None and index >= self.fail_at:
            raise RuntimeError("fake inference failure")
        probability = self.probabilities[index]
        new_state = np.array(feed["state"], copy=True) + np.float32(1.0)
        return np.array([[probability]], dtype=np.float32), new_state


def test_silero_vad_frames_context_and_state():
    session = FakeSession([0.1, 0.9, 0.8])
    vad = SileroVad(session=session, config=FULL_VAD_CONFIG)
    assert vad.available is True
    total = 2 * VAD_FRAME_SIZE + 176  # 1200 samples, 3 frames, last partial
    pcm = np.zeros(total, dtype=np.float32)
    # Distinct marker in the last samples of frame 0 and frame 1.
    pcm[VAD_FRAME_SIZE - 3 : VAD_FRAME_SIZE] = [0.1, 0.2, 0.3]
    pcm[2 * VAD_FRAME_SIZE - 2 : 2 * VAD_FRAME_SIZE] = [0.4, 0.5]

    result = vad.analyze(pcm)
    assert result.available is True
    assert result.total_samples == total
    assert result.frame_probs == pytest.approx((0.1, 0.9, 0.8))
    assert result.silence_mask == (True, False, False)
    assert result.speech_segments == (SpeechSegment(VAD_FRAME_SIZE, total),)

    assert len(session.calls) == 3
    first, second, third = session.calls
    for call in session.calls:
        assert call["input"].shape == (1, VAD_FRAME_SIZE + VAD_CONTEXT_SIZE)
        assert call["input"].dtype == np.float32
        assert call["sr"] == 16000
        assert call["state"].shape == (2, 1, 128)
    # Initial context is zero; next frame's context is previous frame's tail.
    assert np.all(first["input"][0, :VAD_CONTEXT_SIZE] == 0.0)
    assert np.allclose(second["input"][0, :VAD_CONTEXT_SIZE], first["input"][0, -VAD_CONTEXT_SIZE:])
    assert np.allclose(third["input"][0, :VAD_CONTEXT_SIZE], second["input"][0, -VAD_CONTEXT_SIZE:])
    # The last 64 samples of frame 0 (markers + padding) became frame 1's
    # context prefix (last 3 positions of the 64-sample context).
    assert np.allclose(second["input"][0, VAD_CONTEXT_SIZE - 3 : VAD_CONTEXT_SIZE], [0.1, 0.2, 0.3])
    # State carried from the previous output (starts at 0, increments each call).
    assert np.all(first["state"] == 0.0)
    assert np.all(second["state"] == 1.0)
    assert np.all(third["state"] == 2.0)
    # Last short frame was zero-padded.
    assert third["input"].shape == (1, 576)


def test_silero_vad_inference_failure_degrades(caplog):
    session = FakeSession([0.1, 0.9, 0.8], fail_at=1)
    vad = SileroVad(session=session, config=FULL_VAD_CONFIG)
    with caplog.at_level(logging.WARNING):
        result = vad.analyze(np.zeros(3 * VAD_FRAME_SIZE, dtype=np.float32))
    assert result.available is False
    assert result.total_samples == 3 * VAD_FRAME_SIZE
    assert "fake inference failure" in (result.error or "")
    assert result.frame_probs == ()
    assert "降级" in caplog.text
    # Failed analysis does not break the wrapper; later calls still try again.
    assert vad.available is True


def test_silero_vad_cancellation_stops_between_frames():
    cancel = threading.Event()

    def on_call(index):
        if index == 0:
            cancel.set()

    session = FakeSession([0.1, 0.9, 0.8], on_call=on_call)
    vad = SileroVad(session=session, config=FULL_VAD_CONFIG)
    with pytest.raises(ProcessingCancelled):
        vad.analyze(np.zeros(3 * VAD_FRAME_SIZE, dtype=np.float32), cancel_event=cancel)
    assert len(session.calls) == 1

    cancel2 = threading.Event()
    cancel2.set()
    session2 = FakeSession([0.1, 0.9, 0.8])
    vad2 = SileroVad(session=session2, config=FULL_VAD_CONFIG)
    with pytest.raises(ProcessingCancelled):
        vad2.analyze(np.zeros(3 * VAD_FRAME_SIZE, dtype=np.float32), cancel_event=cancel2)
    assert session2.calls == []


def test_silero_vad_empty_or_unavailable_input():
    session = FakeSession([])
    vad = SileroVad(session=session, config=FULL_VAD_CONFIG)
    empty = vad.analyze(np.zeros(0, dtype=np.float32))
    assert empty.available is False
    assert session.calls == []

    broken = SileroVad(model_path="Z:/definitely/missing/silero_vad.onnx")
    assert broken.available is False
    assert broken.init_error
    result = broken.analyze(np.zeros(1024, dtype=np.float32))
    assert result.available is False
    assert result.total_samples == 1024


def test_silero_vad_missing_and_corrupt_model_degrade(caplog, tmp_path):
    with caplog.at_level(logging.WARNING):
        missing = SileroVad(model_path=tmp_path / "missing.onnx")
    assert missing.available is False
    assert "VAD 不可用" in caplog.text

    corrupt_path = tmp_path / "corrupt.onnx"
    corrupt_path.write_bytes(b"not an onnx model")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        corrupt = SileroVad(model_path=corrupt_path)
    assert corrupt.available is False
    assert corrupt.init_error
    assert "VAD 不可用" in caplog.text


# ---------------------------------------------------------------------------
# Real bundled model smoke test
# ---------------------------------------------------------------------------


def test_bundled_model_exists_and_analyzes_silence():
    model_path = bundled_vad_model_path()
    assert model_path.is_file()
    assert model_path.stat().st_size > 1_000_000
    vad = SileroVad()
    assert vad.available is True, vad.init_error
    assert vad.model_path == model_path

    total = 2 * 16000
    result = vad.analyze(np.zeros(total, dtype=np.float32))
    assert result.available is True
    assert result.total_samples == total
    assert result.frame_count == (total + VAD_FRAME_SIZE - 1) // VAD_FRAME_SIZE
    assert max(result.frame_probs) < 0.5
    assert result.speech_segments == ()
    assert result.silence_ratio(0, 16000) > 0.9
