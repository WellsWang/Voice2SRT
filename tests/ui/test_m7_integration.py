"""M7 controller + real TranscriptionPipeline integration tests (fake engines/audio)."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from voice2srt.config import AppConfig
from voice2srt.core.errors import AlignmentError, ModelOutOfMemoryError
from voice2srt.core.models import JobConfig
from voice2srt.core.state import UiState
from voice2srt.pipeline import TranscriptionPipeline
from voice2srt.ui.controller import AppController
from tests.audio.helpers import write_sine_wav
from tests.models.helpers import make_paths
from tests.pipeline.fakes import (
    FakeStageRunner,
    FakeVadAnalyzer,
    make_pipeline_env,
)
from tests.text.helpers import make_units
from tests.ui.helpers import FakeView, ManualRunner, pump_events

pytestmark = pytest.mark.unit

TEXT = "你好，世界！"


def gapped_units(text: str, audio_length: int):
    if text == TEXT:
        return make_units(text, gaps=[0, 4000, 0], unit_samples=1000)
    from tests.pipeline.fakes import default_char_units

    return default_char_units(text, audio_length)


def make_pipeline_controller(
    tmp_path: Path,
    *,
    stage_runner: FakeStageRunner | None = None,
    need_download: bool = False,
):
    paths, manager, config = make_pipeline_env(tmp_path, with_local_models=not need_download)
    if need_download:
        manager.select_model("qwen3-asr-1.7b")
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=gapped_units)
    if stage_runner is not None:
        runner = stage_runner
    analyzer = FakeVadAnalyzer(speech_intervals=[(0, 2200), (5800, 8000)])
    pipeline = TranscriptionPipeline(
        manager,
        config,
        stage_runner=runner,
        vad_factory=lambda: analyzer,
    )
    view = FakeView()
    manual_runner = ManualRunner()
    controller = AppController(
        manager,
        view,
        runner=manual_runner,
        config=config,
        pipeline=pipeline,
    )
    return paths, manager, config, runner, view, manual_runner, controller


def test_controller_default_pipeline_writes_srt_sets_output_ready_and_keeps_old_on_failure(tmp_path):
    paths, manager, config, stage_runner, view, manual_runner, controller = (
        make_pipeline_controller(tmp_path)
    )
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    target = tmp_path / "audio.srt"

    assert controller.state is UiState.IDLE
    assert controller.last_output_path is None
    assert view.output_ready == [None]

    assert controller.request_start(wav, None, True) is True
    assert controller.state is UiState.PROCESSING
    assert view.state is UiState.PROCESSING
    assert len(manual_runner.jobs) == 1
    assert controller.current_job is not None
    assert controller.current_job.audio_path == wav

    manual_runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert controller.current_job is None
    assert target.is_file()
    srt_text = target.read_text(encoding="utf-8-sig")
    assert "你好，" in srt_text and "世界！" in srt_text
    assert controller.last_output_path == target
    assert view.output_ready == [None, target]
    assert view.statuses[-1] == "生成完成：audio.srt（2 条字幕）"
    assert any("生成完成：audio.srt（2 条字幕）" in text for text in view.log_texts())
    assert any("已写出字幕" in text for text in view.log_texts())
    assert view.progress[-1] == ("done", 1, 1, "生成完成：audio.srt（2 条字幕）")
    assert any(stage == "asr" and total == 100 for stage, _cur, total, _msg in view.progress)
    assert view.errors == []
    assert list(paths.temp_dir.glob("voice2srt-*")) == []

    # A later failure must surface a readable error, keep the previous output path,
    # and leave the previously generated SRT untouched.
    old_bytes = target.read_bytes()
    stage_runner.align_error = AlignmentError("分块 0 对齐失败（已尝试 3 次）：模拟")
    assert controller.request_start(wav, None, True) is True
    manual_runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert view.errors[-1][0] == "处理失败"
    assert "分块 0 对齐失败" in view.errors[-1][1]
    assert view.statuses[-1] == "处理失败"
    assert any("分块 0 对齐失败" in text for text in view.log_texts("ERROR"))
    assert target.read_bytes() == old_bytes  # cancellation/failure never replaces old SRT
    assert controller.last_output_path == target
    assert view.output_ready == [None, target]  # unchanged by failure
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


def test_controller_reports_pipeline_oom_error_with_hint(tmp_path):
    stage_runner = FakeStageRunner(
        asr_texts=TEXT,
        unit_builder=gapped_units,
        asr_error=ModelOutOfMemoryError(
            "显存不足：语音识别失败。请改用更轻量的本地模型（例如 Qwen3-ASR-0.6B），或使用 CPU 模式后重试。"
        ),
    )
    _paths, _manager, _config, _runner, view, manual_runner, controller = (
        make_pipeline_controller(tmp_path, stage_runner=stage_runner)
    )
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    assert controller.request_start(wav, None, True) is True
    manual_runner.run_all()
    pump_events(controller)
    assert controller.state is UiState.IDLE
    assert view.errors[-1][0] == "处理失败"
    assert "改用更轻量的本地模型" in view.errors[-1][1]
    assert "CPU 模式" in view.errors[-1][1]
    assert not (tmp_path / "audio.srt").exists()
    assert controller.last_output_path is None


def test_flow_b_download_then_auto_continues_into_real_pipeline(tmp_path):
    paths, manager, config, stage_runner, view, manual_runner, controller = (
        make_pipeline_controller(tmp_path, need_download=True)
    )
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    target = tmp_path / "audio.srt"
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert manager.is_model_local("qwen3-asr-1.7b") is False

    assert controller.request_start(wav, None, True) is True
    assert controller.state is UiState.DOWNLOADING
    assert len(manual_runner.jobs) == 1
    manual_runner.run_all()  # planning job
    pump_events(controller)
    assert controller.download_phase == "confirming"

    assert controller.confirm_download(1) is True
    assert len(manual_runner.jobs) == 1
    manual_runner.run_all()  # download job
    pump_events(controller)
    # Trigger B automatically starts processing after successful install.
    assert controller.state is UiState.PROCESSING
    assert manager.is_model_local("qwen3-asr-1.7b") is True
    assert len(manual_runner.jobs) == 1
    assert stage_runner.asr_calls == 0

    manual_runner.run_all()
    pump_events(controller)
    assert controller.state is UiState.IDLE
    assert target.is_file()
    srt_text = target.read_text(encoding="utf-8-sig")
    assert "你好，" in srt_text and "世界！" in srt_text
    assert controller.last_output_path == target
    assert view.output_ready[-1] == target
    assert stage_runner.asr_calls == 1 and stage_runner.align_calls == 1
    assert len(stage_runner.asr_requests[0]["chunks"]) == 1
    assert view.errors == []
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


def test_controller_cancel_pipeline_keeps_previous_output_and_returns_idle(tmp_path):
    stage_runner = FakeStageRunner(asr_texts=TEXT, unit_builder=gapped_units)
    _paths, _manager, _config, stage_runner, view, manual_runner, controller = (
        make_pipeline_controller(tmp_path, stage_runner=stage_runner)
    )
    target = tmp_path / "audio.srt"
    target.write_text("old subtitle", encoding="utf-8")
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    assert controller.request_start(wav, None, True) is True
    assert controller.state is UiState.PROCESSING
    assert controller.cancel_current() is True
    assert view.statuses[-1] == "正在取消处理…"
    manual_runner.run_all()
    pump_events(controller)
    assert controller.state is UiState.IDLE
    assert view.statuses[-1] == "已取消处理"
    assert target.read_text(encoding="utf-8") == "old subtitle"
    assert controller.last_output_path is None
    assert view.output_ready == [None]
    assert stage_runner.asr_calls == 0 and stage_runner.align_calls == 0
