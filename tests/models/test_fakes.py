from __future__ import annotations

import numpy as np
import pytest

from voice2srt.align import ForcedAligner
from voice2srt.asr import AsrEngine
from voice2srt.core.models import AlignedUnit
from voice2srt.models.fakes import FakeAlignerAdapter, FakeAsrAdapter

pytestmark = pytest.mark.unit


def test_fake_asr_adapter_implements_protocol_and_records_calls():
    adapter = FakeAsrAdapter(text="你好，世界。", language="Chinese")
    assert isinstance(adapter, AsrEngine)
    assert adapter.name() == "fake_asr"
    audio = np.zeros(16000, dtype=np.float32)

    result = adapter.transcribe(audio, 16000)

    assert result.text == "你好，世界。"
    assert result.language == "Chinese"
    assert adapter.calls == [(16000, 16000)]


def test_fake_aligner_adapter_preset_units_and_default_single_unit():
    audio = np.zeros(3200, dtype=np.float32)
    preset = [AlignedUnit("你", 0, 1, 0, 1600), AlignedUnit("好", 1, 2, 1600, 3200)]
    adapter = FakeAlignerAdapter(preset)
    assert isinstance(adapter, ForcedAligner)
    assert adapter.align(audio, "你好", "Chinese") == preset
    assert adapter.calls == [(3200, "你好", "Chinese")]

    default = FakeAlignerAdapter()
    units = default.align(audio, "你好", "Chinese")
    assert len(units) == 1
    assert units[0].start_sample == 0 and units[0].end_sample == 3200
    assert units[0].char_start == 0 and units[0].char_end == 2
    assert default.align(audio, "", "Chinese") == []

    # Returned list is a copy: mutating it must not affect preset units.
    result = adapter.align(audio, "你好", "Chinese")
    result.clear()
    assert adapter.align(audio, "你好", "Chinese") == preset
