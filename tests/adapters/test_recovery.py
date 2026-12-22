from __future__ import annotations

import numpy as np
import pytest

from voice2srt.align.mapping import is_alignment_kept_char
from voice2srt.align.recovery import align_with_recovery
from voice2srt.align.validation import AlignmentValidationError, validate_alignment
from voice2srt.core.errors import AlignmentError, ModelOutOfMemoryError, ProcessingCancelled
from voice2srt.core.models import AlignedUnit

pytestmark = pytest.mark.unit


def _kept_refs(text: str) -> list[tuple[int, str]]:
    return [(index, ch) for index, ch in enumerate(text) if is_alignment_kept_char(ch)]


def valid_units(
    text: str,
    *,
    start: int = 0,
    end: int = 2000,
    char_offset: int = 0,
    zero_index: int | None = None,
) -> list[AlignedUnit]:
    refs = _kept_refs(text)
    if not refs:
        return []
    count = len(refs)
    span = end - start
    units: list[AlignedUnit] = []
    for index, (orig, ch) in enumerate(refs):
        unit_start = start + (span * index) // count
        unit_end = start + (span * (index + 1)) // count
        if zero_index == index:
            unit_end = unit_start
        units.append(
            AlignedUnit(
                text=ch,
                char_start=char_offset + orig,
                char_end=char_offset + orig + 1,
                start_sample=unit_start,
                end_sample=unit_end,
            )
        )
    return units


def overlapping_units(text: str, *, start: int = 0, end: int = 2000, char_offset: int = 0) -> list[AlignedUnit]:
    """Units that cover all text but overlap between token 1 and 2."""
    units = valid_units(text, start=start, end=end, char_offset=char_offset)
    if len(units) < 3:
        raise AssertionError("need at least 3 tokens")
    middle = units[1]
    third = units[2]
    overlap = max(1, (third.end_sample - third.start_sample) // 3)
    units[2] = AlignedUnit(
        text=third.text,
        char_start=third.char_start,
        char_end=third.char_end,
        start_sample=max(0, middle.end_sample - overlap),
        end_sample=third.end_sample,
    )
    return units


class ScriptedAligner:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def align(self, audio, text, language):
        self.calls.append(
            {
                "length": len(audio),
                "text": text,
                "language": language,
                "samples": np.array(audio, copy=True),
            }
        )
        if not self.responses:
            raise AssertionError("unexpected aligner call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            return response(audio, text, language)
        return response


def test_recovery_direct_success_with_zero_duration_units():
    text = "你好世界"
    units = valid_units(text, start=0, end=4000, zero_index=1)
    aligner = ScriptedAligner(units)
    outcome = align_with_recovery(
        aligner,
        np.zeros(4000, dtype=np.float32),
        text,
        "Chinese",
        chunk_index=0,
    )
    assert outcome.mode == "direct"
    assert outcome.attempts == 1
    assert outcome.failed_attempts == ()
    assert outcome.units == tuple(units)
    assert len(aligner.calls) == 1
    # Zero-duration unit preserved exactly.
    assert outcome.units[1].start_sample == outcome.units[1].end_sample


def test_recovery_splits_by_vad_segments_and_offsets_results():
    text = "你好世界"
    length = 2000
    audio = np.zeros(length, dtype=np.float32)
    initial = overlapping_units(text, end=length)  # fails validation (overlap)
    aligner = ScriptedAligner(
        initial,
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
    )
    outcome = align_with_recovery(
        aligner,
        audio,
        text,
        "Chinese",
        vad_segments=[(0, 1000), (1000, 2000)],
        chunk_index=3,
    )
    assert outcome.mode == "vad_split"
    assert outcome.attempts == 2
    assert len(outcome.failed_attempts) == 1
    assert "相邻单元时间重叠" in outcome.failed_attempts[0]
    assert [call["text"] for call in aligner.calls] == ["你好世界", "你好", "世界"]
    assert [call["length"] for call in aligner.calls] == [2000, 1000, 1000]
    # VAD is a regular alignment; segment 2 units are offset by 1000 samples
    # and their char ranges by the original substring offset (2).
    units = outcome.units
    assert [(u.text, u.char_start, u.char_end, u.start_sample, u.end_sample) for u in units] == [
        ("你", 0, 1, 0, 500),
        ("好", 1, 2, 500, 1000),
        ("世", 2, 3, 1000, 1500),
        ("界", 3, 4, 1500, 2000),
    ]
    report = validate_alignment(units, text, length)
    assert report.covered_kept_chars == 4


def test_recovery_falls_back_to_sentence_split_when_vad_split_fails():
    text = "你好。世界！"
    length = 2000
    audio = np.zeros(length, dtype=np.float32)
    initial = overlapping_units(text, end=length)
    aligner = ScriptedAligner(
        initial,
        AlignmentError("simulated VAD split failure"),
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
    )
    outcome = align_with_recovery(
        aligner,
        audio,
        text,
        "Chinese",
        vad_segments=[(0, 1000), (1000, 2000)],
        chunk_index=7,
    )
    assert outcome.mode == "sentence_split"
    assert outcome.attempts == 3
    assert len(outcome.failed_attempts) == 2
    assert "按 VAD 语音段拆小" in outcome.failed_attempts[1]
    assert [call["text"] for call in aligner.calls] == [
        "你好。世界！",
        "你好",
        "你好。",
        "世界！",
    ]
    # Sentence 0 maps into [0, 1000), sentence 1 into [1000, 2000) with char offset 3.
    assert [(u.text, u.char_start, u.char_end, u.start_sample, u.end_sample) for u in outcome.units] == [
        ("你", 0, 1, 0, 500),
        ("好", 1, 2, 500, 1000),
        ("世", 3, 4, 1000, 1500),
        ("界", 4, 5, 1500, 2000),
    ]
    assert validate_alignment(outcome.units, text, length).covered_kept_chars == 4


def test_recovery_sentence_split_without_vad_segments():
    text = "Hello world. This is fine!"
    length = 4000
    initial = overlapping_units(text, end=length)
    aligner = ScriptedAligner(
        initial,
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
    )
    outcome = align_with_recovery(
        aligner,
        np.zeros(length, dtype=np.float32),
        text,
        "English",
        vad_segments=[],
        chunk_index=1,
    )
    assert outcome.mode == "sentence_split"
    assert outcome.attempts == 2
    assert [call["text"] for call in aligner.calls] == [
        "Hello world. This is fine!",
        "Hello world.",
        " This is fine!",
    ]
    # char offsets of second sentence start at index 12.
    second_units = [u for u in outcome.units if u.char_start >= 12]
    assert second_units[0].char_start == 13  # 'T' (space at 12)
    assert validate_alignment(outcome.units, text, length).covered_kept_chars == 20


def test_recovery_exhausted_raises_alignment_error_with_chunk_index():
    text = "你好。世界！"
    length = 2000
    initial = overlapping_units(text, end=length)

    def invalid_sub(audio, sub_text, language):
        units = valid_units(sub_text, start=0, end=len(audio))
        return units[:-1]  # drop last token -> coverage failure

    def invalid_sub_sentence(audio, sub_text, language):
        units = valid_units(sub_text, start=0, end=len(audio))
        return units[:-1]

    aligner = ScriptedAligner(
        initial,
        invalid_sub,
        invalid_sub_sentence,
        invalid_sub_sentence,
    )
    with pytest.raises(AlignmentError) as excinfo:
        align_with_recovery(
            aligner,
            np.zeros(length, dtype=np.float32),
            text,
            "Chinese",
            vad_segments=[(0, 1000), (1000, 2000)],
            chunk_index=5,
        )
    message = str(excinfo.value)
    assert "分块 5 对齐失败" in message
    assert "已尝试 3 次" in message
    assert "按句拆小" in message
    # Overall attempt, VAD first segment attempt, then sentence 0 fails and stops.
    assert len(aligner.calls) == 3


def test_recovery_initial_exception_raises_alignment_error_and_oom_propagates():
    text = "你好世界"
    audio = np.zeros(2000, dtype=np.float32)
    aligner = ScriptedAligner(RuntimeError("unexpected model failure"))
    with pytest.raises(AlignmentError, match="分块 9 对齐失败"):
        align_with_recovery(aligner, audio, text, "Chinese", chunk_index=9)
    assert len(aligner.calls) == 1

    # Raw CUDA OOM is translated and never swallowed into a generic AlignmentError.
    oom = ScriptedAligner(RuntimeError("CUDA out of memory"))
    with pytest.raises(ModelOutOfMemoryError) as oom_info:
        align_with_recovery(oom, audio, text, "Chinese", chunk_index=9)
    assert "改用更轻量的本地模型" in str(oom_info.value)
    assert "CPU 模式" in str(oom_info.value)
    # Already-translated OOM exceptions propagate unchanged.
    translated_oom = ScriptedAligner(ModelOutOfMemoryError("显存不足：请改用更轻量的本地模型"))
    with pytest.raises(ModelOutOfMemoryError, match="改用更轻量"):
        align_with_recovery(translated_oom, audio, text, "Chinese", chunk_index=9)
    cancelled = ScriptedAligner(ProcessingCancelled("已取消"))
    with pytest.raises(ProcessingCancelled):
        align_with_recovery(cancelled, audio, text, "Chinese", chunk_index=0)


def test_recovery_empty_text_and_invalid_inputs():
    aligner = ScriptedAligner()
    outcome = align_with_recovery(aligner, np.zeros(1000, dtype=np.float32), "，。！", "Chinese")
    assert outcome.mode == "empty"
    assert outcome.attempts == 0
    assert outcome.units == ()
    assert aligner.calls == []

    with pytest.raises(ValueError, match="一维"):
        align_with_recovery(aligner, np.zeros((2, 10), dtype=np.float32), "你好", "Chinese")
    aligner2 = ScriptedAligner()
    with pytest.raises(AlignmentError, match="分块 2 对齐失败：分块音频为空"):
        align_with_recovery(aligner2, np.zeros(0, dtype=np.float32), "你好", "Chinese", chunk_index=2)
    assert aligner2.calls == []


def test_recovery_vad_split_with_single_segment_keeps_sentence_path():
    text = "你好。世界！"
    length = 2000
    initial = overlapping_units(text, end=length)
    aligner = ScriptedAligner(
        initial,
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
        lambda a, t, l: valid_units(t, start=0, end=len(a)),
    )
    # One VAD segment covers the whole chunk -> not a split; sentence path runs.
    outcome = align_with_recovery(
        aligner,
        np.zeros(length, dtype=np.float32),
        text,
        "Chinese",
        vad_segments=[(0, length)],
        chunk_index=0,
    )
    assert outcome.mode == "sentence_split"
    assert outcome.attempts == 2
    assert [call["text"] for call in aligner.calls][1:] == ["你好。", "世界！"]
