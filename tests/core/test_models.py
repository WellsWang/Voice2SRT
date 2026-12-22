from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from voice2srt.align import ForcedAligner
from voice2srt.asr import AsrEngine
from voice2srt.core.events import (
    CancelledEvent,
    DoneEvent,
    DownloadProgressEvent,
    ErrorEvent,
    LogEvent,
    ProgressEvent,
    StageEvent,
)
from voice2srt.core.models import (
    AlignedUnit,
    ComponentKind,
    ComponentSpec,
    JobConfig,
    ModelSpec,
    RawTranscript,
    SourceSpec,
)
from voice2srt.core.state import UiState

pytestmark = pytest.mark.unit


def test_component_spec_sources_prefer_modelscope_then_huggingface():
    comp = ComponentSpec(
        id="qwen3-asr-1.7b",
        kind=ComponentKind.ASR,
        adapter="qwen3_asr",
        version="2026-12-22-m0",
        modelscope=SourceSpec("Qwen/Qwen3-ASR-1.7B", "ms-sha"),
        huggingface=SourceSpec("Qwen/Qwen3-ASR-1.7B", "hf-sha"),
    )
    assert comp.sources() == (
        ("modelscope", SourceSpec("Qwen/Qwen3-ASR-1.7B", "ms-sha")),
        ("huggingface", SourceSpec("Qwen/Qwen3-ASR-1.7B", "hf-sha")),
    )
    assert comp.has_any_source()
    with pytest.raises(FrozenInstanceError):
        comp.id = "changed"  # type: ignore[misc]


def test_component_spec_without_sources():
    comp = ComponentSpec(id="x", kind=ComponentKind.ALIGNER, adapter="qwen3_forced_aligner", version="v1")
    assert comp.sources() == ()
    assert not comp.has_any_source()


def test_model_spec_converts_components_and_has_defaults():
    model = ModelSpec(id="qwen3-asr-1.7b", display_name="Qwen3-ASR-1.7B", components=["asr", "aligner"])  # type: ignore[arg-type]
    assert model.components == ("asr", "aligner")
    assert model.enabled is True
    assert model.recommended is False
    assert model.sort_order == 100


def test_raw_transcript_defaults_and_types():
    transcript = RawTranscript("你好")
    assert transcript.language == ""
    with pytest.raises(TypeError):
        RawTranscript(text=123)  # type: ignore[arg-type]


def test_aligned_unit_accepts_zero_duration_units():
    unit = AlignedUnit(
        text="令",
        char_start=1,
        char_end=2,
        start_sample=160,
        end_sample=160,
        confidence=0.9,
    )
    assert unit.duration_samples == 0
    assert unit.text == "令"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text": "", "char_start": 0, "char_end": 1, "start_sample": 0, "end_sample": 1},
        {"text": "a", "char_start": -1, "char_end": 1, "start_sample": 0, "end_sample": 1},
        {"text": "a", "char_start": 2, "char_end": 1, "start_sample": 0, "end_sample": 1},
        {"text": "a", "char_start": 0, "char_end": 1, "start_sample": -1, "end_sample": 1},
        {"text": "a", "char_start": 0, "char_end": 1, "start_sample": 4, "end_sample": 3},
        {
            "text": "a",
            "char_start": 0,
            "char_end": 1,
            "start_sample": 0,
            "end_sample": 1,
            "confidence": float("nan"),
        },
    ],
)
def test_aligned_unit_rejects_invalid_ranges(kwargs):
    with pytest.raises(ValueError):
        AlignedUnit(**kwargs)


def test_job_config_normalizes_paths_and_defaults():
    job = JobConfig(audio_path="a.mp3", output_dir=None, model_id="qwen3-asr-0.6b")  # type: ignore[arg-type]
    assert job.audio_path == Path("a.mp3")
    assert job.output_dir is None
    assert job.keep_comma_period is True

    job2 = JobConfig(
        audio_path=Path("a.mp3"),
        output_dir="out",
        model_id="qwen3-asr-1.7b",
        keep_comma_period=False,
    )
    assert job2.output_dir == Path("out")
    assert job2.keep_comma_period is False


def test_job_config_rejects_blank_model_and_non_bool_flag():
    with pytest.raises(ValueError):
        JobConfig(audio_path=Path("a.mp3"), output_dir=None, model_id="   ")
    with pytest.raises(TypeError):
        JobConfig(audio_path=Path("a.mp3"), output_dir=None, model_id="m", keep_comma_period="yes")  # type: ignore[arg-type]


def test_ui_state_values_and_is_busy():
    assert UiState.IDLE == "idle"
    assert UiState.IDLE.is_busy is False
    assert UiState.DOWNLOADING.is_busy is True
    assert UiState.PROCESSING.is_busy is True


def test_asr_engine_protocol_is_structural():
    class FakeAsr:
        def name(self) -> str:
            return "fake"

        def transcribe(self, audio, sample_rate):
            return RawTranscript("ok")

    class Incomplete:
        def name(self) -> str:
            return "incomplete"

    assert isinstance(FakeAsr(), AsrEngine)
    assert not isinstance(Incomplete(), AsrEngine)


def test_forced_aligner_protocol_is_structural():
    class FakeAligner:
        def align(self, audio, text, language):
            return []

    class Incomplete:
        def align_all(self):
            return []

    assert isinstance(FakeAligner(), ForcedAligner)
    assert not isinstance(Incomplete(), ForcedAligner)


def test_stage_event_validates_step_pair():
    event = StageEvent(stage="asr", message="正在识别模型", step=2, total_steps=5)
    assert event.step == 2
    StageEvent(stage="decode")
    with pytest.raises(ValueError):
        StageEvent(stage="asr", step=1)
    with pytest.raises(ValueError):
        StageEvent(stage="asr", step=1, total_steps=0)
    with pytest.raises(ValueError):
        StageEvent(stage="asr", step=6, total_steps=5)
    with pytest.raises(ValueError):
        StageEvent(stage="  ")


def test_progress_event_percent_and_validation():
    event = ProgressEvent(stage="asr", current=1, total=4, message="第 1/4 块")
    assert event.percent == pytest.approx(25.0)
    ProgressEvent(stage="x", current=0, total=1)
    ProgressEvent(stage="x", current=1, total=1)
    with pytest.raises(ValueError):
        ProgressEvent(stage="x", current=2, total=1)
    with pytest.raises(ValueError):
        ProgressEvent(stage="x", current=-1, total=1)
    with pytest.raises(ValueError):
        ProgressEvent(stage="x", current=0, total=0)
    with pytest.raises(ValueError):
        ProgressEvent(stage="", current=0, total=1)


def test_download_progress_event_percentages_and_validation():
    event = DownloadProgressEvent(
        component_id="qwen3-asr-1.7b",
        component_index=1,
        component_count=2,
        bytes_downloaded=50,
        bytes_total=200,
        overall_bytes_downloaded=150,
        overall_bytes_total=600,
        speed_bps=12.5,
    )
    assert event.component_percent == pytest.approx(25.0)
    assert event.overall_percent == pytest.approx(25.0)

    unknown = DownloadProgressEvent(
        component_id="c",
        component_index=2,
        component_count=2,
        bytes_downloaded=10,
        bytes_total=None,
        overall_bytes_downloaded=10,
        overall_bytes_total=None,
    )
    assert unknown.component_percent is None
    assert unknown.overall_percent is None

    with pytest.raises(ValueError):
        DownloadProgressEvent("c", 0, 2, 0, 10, 0, 10)
    with pytest.raises(ValueError):
        DownloadProgressEvent("c", 3, 2, 0, 10, 0, 10)
    with pytest.raises(ValueError):
        DownloadProgressEvent("c", 1, 2, 11, 10, 0, 10)
    with pytest.raises(ValueError):
        DownloadProgressEvent("c", 1, 2, 0, 10, 11, 10)
    with pytest.raises(ValueError):
        DownloadProgressEvent("c", 1, 2, 0, 10, 0, 10, speed_bps=-1)


def test_log_done_error_cancelled_events():
    log = LogEvent("hello", "WARNING")
    assert log.level == "WARNING"
    with pytest.raises(ValueError):
        LogEvent("hello", "VERBOSE")

    assert DoneEvent(result={"path": "a.srt"}).result == {"path": "a.srt"}
    assert ErrorEvent("失败", error_type="AlignmentError", detail="trace").message == "失败"
    assert CancelledEvent().message == "已取消"
    assert CancelledEvent(stage="asr").stage == "asr"
