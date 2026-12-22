from __future__ import annotations

import threading
from pathlib import Path

import pytest

from voice2srt.config import DownloadConfig
from voice2srt.core.events import (
    CancelledEvent,
    DoneEvent,
    DownloadProgressEvent,
    LogEvent,
    ProgressEvent,
    StageEvent,
)
from voice2srt.core.models import JobConfig
from voice2srt.core.state import UiState
from voice2srt.models.fakes import write_fake_component
from voice2srt.ui.controller import (
    CONFIG_CHANGED_MESSAGE,
    EMPTY_CATALOG_MESSAGE,
    NOTE_SELECTION,
    NOTE_START,
    AppController,
)
from tests.models.helpers import DEFAULT_TEMPLATE_TEXT, make_paths, model_block
from tests.ui.helpers import (
    FakeView,
    ManualRunner,
    make_controller,
    pump_events,
    run_jobs_and_pump,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def write_config(paths, text: str) -> None:
    paths.models_config_path.write_text(text, encoding="utf-8")


def disable_model_block(text: str, model_id: str) -> str:
    marker = f'[[models]]\nid = "{model_id}"\n'
    start = text.index(marker)
    next_block = text.find("[[models]]", start + len(marker))
    end = len(text) if next_block == -1 else next_block
    block = text[start:end]
    assert "enabled = true" in block
    return text[:start] + block.replace("enabled = true", "enabled = false", 1) + text[end:]


def make_local_06(manager) -> None:
    write_fake_component(manager.models_root, manager.snapshot.components["qwen3-asr-0.6b"])
    write_fake_component(manager.models_root, manager.snapshot.components["qwen3-forced-aligner-0.6b"])


def setup_local_06(tmp_path: Path, processing_work=None):
    values = make_controller(tmp_path, processing_work=processing_work)
    paths, fake, manager, runner, view, controller = values
    make_local_06(manager)
    controller.refresh_models_requested()
    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    assert controller.state is UiState.IDLE
    return values


def make_audio(tmp_path: Path, name: str = "audio.mp3") -> Path:
    path = tmp_path / name
    path.write_bytes(b"ID3-fake-audio")
    return path


def plan_flow_06(controller, runner):
    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    runner.run_all()
    pump_events(controller)
    assert controller.download_phase == "confirming"


# ---------------------------------------------------------------------------
# initial state
# ---------------------------------------------------------------------------


def test_initial_view_and_default_state(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert view.model_statuses[-1] == ("Qwen3-ASR-1.7B", False, None)
    assert view.statuses[-1] == "就绪"
    assert view.catalog_messages[-1] == ((), None)
    assert paths.models_config_path.is_file()
    assert runner.jobs == []


# ---------------------------------------------------------------------------
# flow A: selecting a non-local model
# ---------------------------------------------------------------------------


def test_flow_a_confirm_download_progress_and_local_label(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)

    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    # Immediately after selection: planning phase, dialog opened, controls locked.
    assert view.state is UiState.DOWNLOADING
    assert controller.state is UiState.DOWNLOADING
    assert view.opened_dialogs == [(1, "Qwen3-ASR-0.6B", "A")]
    assert view.statuses[-1].startswith("正在获取 Qwen3-ASR-0.6B 的下载信息")
    assert controller.download_phase == "planning"
    assert len(runner.jobs) == 1
    assert fake.calls == []
    assert view.plan_infos == []

    # Background selection is ignored while downloading; view snaps back to the selected model.
    assert controller.select_model_requested("qwen3-asr-1.7b") is False
    assert view.selected_model_id == "qwen3-asr-0.6b"

    # Run metadata planning and pump its result.
    runner.run_all()
    pump_events(controller)
    assert controller.download_phase == "confirming"
    assert len(view.plan_infos) == 1
    info = view.plan_infos[0]
    assert info.flow_id == 1
    assert info.model_id == "qwen3-asr-0.6b"
    assert info.model_name == "Qwen3-ASR-0.6B"
    assert info.origin == "A"
    assert [c.component_id for c in info.missing_components] == [
        "qwen3-asr-0.6b",
        "qwen3-forced-aligner-0.6b",
    ]
    assert [c.size_bytes for c in info.missing_components] == [100, 100]
    assert info.total_bytes == 200
    assert info.destination == manager.models_root
    assert info.source_text == "ModelScope（失败时自动尝试 Hugging Face）"
    assert info.note == NOTE_SELECTION
    assert view.closed_dialogs == []
    assert runner.jobs == []
    assert fake.calls == []
    assert view.state is UiState.DOWNLOADING

    # Confirm → download job starts.
    assert controller.confirm_download(1) is True
    assert controller.download_phase == "downloading"
    assert view.downloading[-1] == (1, 200)
    assert len(runner.jobs) == 1

    # Run download worker and pump progress + success.
    runner.run_all()
    pump_events(controller)

    assert view.download_progress, "progress events should reach the dialog"
    assert all(flow_id == 1 for flow_id, _event in view.download_progress)
    last_event = view.download_progress[-1][1]
    assert last_event.overall_bytes_downloaded == 200
    assert last_event.overall_percent == pytest.approx(100.0)
    assert len(fake.calls) == 1

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert view.closed_dialogs == [1]
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）"]
    assert view.selected_model_id == "qwen3-asr-0.6b"
    assert manager.is_model_local("qwen3-asr-0.6b") is True
    assert manager.is_model_local("qwen3-asr-1.7b") is False
    assert view.model_statuses[-1] == ("Qwen3-ASR-0.6B（本地）", True, None)
    assert view.statuses[-1] == "模型已就绪，可离线使用"
    assert runner.jobs == []
    assert any("下载完成，已就绪（本地）" in text for text in view.log_texts())


def test_flow_a_unknown_size_falls_back_to_unknown_and_still_downloads(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(
        tmp_path, fake_kwargs={"plan_error": "metadata down"}
    )
    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    runner.run_all()
    pump_events(controller)

    info = view.plan_infos[-1]
    assert info.total_bytes is None
    assert [c.size_bytes for c in info.missing_components] == [None, None]
    assert any("大小未知" in text for text in view.log_texts("WARNING"))
    assert controller.download_phase == "confirming"

    assert controller.confirm_download(info.flow_id) is True
    runner.run_all()
    pump_events(controller)
    assert controller.state is UiState.IDLE
    assert manager.is_model_local("qwen3-asr-0.6b") is True
    assert view.download_progress[-1][1].overall_bytes_total == 200


def test_flow_a_source_text_uses_download_config_order(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(
        tmp_path, download_config=DownloadConfig(source_order=("huggingface",))
    )
    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    runner.run_all()
    pump_events(controller)
    assert view.plan_infos[-1].source_text == "Hugging Face"
    info = view.plan_infos[-1]
    controller.cancel_download(info.flow_id)


def test_flow_a_cancel_in_confirmation_reverts_selection_without_download(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    plan_flow_06(controller, runner)
    assert manager.selected_model_id == "qwen3-asr-0.6b"

    assert controller.cancel_download(1) is True

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]
    assert view.closed_dialogs == [1]
    assert view.statuses[-1] == "已取消下载模型，模型未安装"
    assert fake.calls == []
    assert runner.jobs == []
    assert manager.is_model_local("qwen3-asr-0.6b") is False


def test_flow_a_cancel_during_planning_ignores_late_plan_event(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    assert controller.download_phase == "planning"
    assert len(runner.jobs) == 1

    assert controller.cancel_download(1) is True
    assert controller.state is UiState.IDLE
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert view.closed_dialogs == [1]

    # Late planning result from the abandoned job must be ignored.
    runner.run_all()
    pump_events(controller)
    assert view.plan_infos == []
    assert view.opened_dialogs == [(1, "Qwen3-ASR-0.6B", "A")]
    assert controller.state is UiState.IDLE
    assert fake.calls == []
    assert runner.jobs == []


def test_flow_a_download_error_then_retry_succeeds(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    fake.fail_components = {"qwen3-asr-0.6b"}
    plan_flow_06(controller, runner)

    assert controller.confirm_download(1) is True
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.DOWNLOADING
    assert controller.download_phase == "failed"
    assert len(view.download_errors) == 1
    flow_id, message, downloaded, total = view.download_errors[0]
    assert flow_id == 1
    assert "模拟下载失败" in message
    assert downloaded == 50  # fake progress event before failure
    assert total == 200
    assert view.closed_dialogs == []
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B"
    assert view.statuses[-1] == "模型下载失败，可重试或取消"

    fake.fail_components = set()
    assert controller.retry_download(1) is True
    assert controller.download_phase == "downloading"
    assert view.downloading[-1] == (1, 200)
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE
    assert view.closed_dialogs == [1]
    assert manager.is_model_local("qwen3-asr-0.6b") is True
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）"]
    assert view.statuses[-1] == "模型已就绪，可离线使用"
    # One failed call + one successful retry, both requesting the same two components.
    assert len(fake.calls) == 2
    assert [[c.id for c in call] for call in fake.calls] == [
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
    ]


def test_flow_a_download_error_then_cancel_reverts_selection(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    fake.fail_components = {"qwen3-asr-0.6b"}
    plan_flow_06(controller, runner)
    assert controller.confirm_download(1) is True
    runner.run_all()
    pump_events(controller)
    assert controller.download_phase == "failed"

    assert controller.cancel_download(1) is True
    assert controller.state is UiState.IDLE
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert view.closed_dialogs == [1]
    assert view.statuses[-1] == "已取消下载模型，模型未安装"
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert runner.jobs == []


def test_flow_a_cancel_while_download_job_pending_discards_model(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    plan_flow_06(controller, runner)
    assert controller.confirm_download(1) is True
    assert len(runner.jobs) == 1  # download worker queued, not yet run

    assert controller.cancel_download(1) is True
    assert controller.download_phase == "cancelling"
    assert view.cancelling[-1] == (1, "正在取消下载…")
    assert controller.state is UiState.DOWNLOADING
    assert view.closed_dialogs == []

    # Now the worker runs; it observes the cancel event and exits without committing.
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE
    assert view.closed_dialogs == [1]
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert not (manager.models_root / "qwen3-asr-0.6b").exists()
    assert view.statuses[-1] == "已取消下载，模型未安装"
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]


# ---------------------------------------------------------------------------
# flow B: start button with a missing model + placeholder processing
# ---------------------------------------------------------------------------


def test_flow_b_download_then_auto_start_processing(tmp_path):
    started: list[JobConfig] = []

    def processing_work(job, emit, cancel):
        started.append(job)
        assert not cancel.is_set()
        emit(StageEvent(stage="asr", message="正在处理音频", step=1, total_steps=2))
        emit(ProgressEvent(stage="asr", current=1, total=2, message="处理 1/2"))
        emit(LogEvent("来自处理任务的日志"))
        emit(DoneEvent(message="处理完成（测试）"))

    _paths, fake, manager, runner, view, controller = make_controller(
        tmp_path, processing_work=processing_work
    )
    audio = make_audio(tmp_path)

    assert controller.request_start(audio, None, False) is True
    assert controller.state is UiState.DOWNLOADING
    assert view.opened_dialogs == [(1, "Qwen3-ASR-1.7B", "B")]
    assert runner.jobs and controller.download_phase == "planning"
    assert started == []

    runner.run_all()
    pump_events(controller)
    info = view.plan_infos[-1]
    assert info.origin == "B"
    assert info.model_id == "qwen3-asr-1.7b"
    assert info.note == NOTE_START
    assert [c.component_id for c in info.missing_components] == [
        "qwen3-asr-1.7b",
        "qwen3-forced-aligner-0.6b",
    ]
    assert info.total_bytes == 200

    assert controller.confirm_download(1) is True
    runner.run_all()
    pump_events(controller)

    # Download succeeded and the placeholder processing job was started automatically.
    assert manager.is_model_local("qwen3-asr-1.7b") is True
    assert view.labels == ["Qwen3-ASR-1.7B（本地）", "Qwen3-ASR-0.6B"]
    assert view.closed_dialogs == [1]
    assert controller.state is UiState.PROCESSING
    assert view.state is UiState.PROCESSING
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert started == []  # processing worker queued, not run yet
    assert len(runner.jobs) == 1
    assert fake.calls and [c.id for c in fake.calls[0]] == [
        "qwen3-asr-1.7b",
        "qwen3-forced-aligner-0.6b",
    ]

    # Run processing worker and pump its events.
    runner.run_all()
    pump_events(controller)

    assert len(started) == 1
    job = started[0]
    assert job.audio_path == audio
    assert job.output_dir is None
    assert job.model_id == "qwen3-asr-1.7b"
    assert job.keep_comma_period is False
    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert ("asr", 1, 2, "处理 1/2") in view.progress
    assert view.progress[-1] == ("done", 1, 1, "处理完成（测试）")
    assert "正在处理音频" in view.statuses
    assert "处理 1/2" in view.statuses
    assert view.statuses[-1] == "处理完成（测试）"
    assert "来自处理任务的日志" in view.log_texts()
    assert "处理完成（测试）" in view.log_texts()
    assert view.errors == []
    assert runner.jobs == []


def test_flow_b_validation_errors_do_not_touch_model_or_jobs(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    existing_audio = make_audio(tmp_path, "audio.mp3")
    mp4 = tmp_path / "video.mp4"
    mp4.write_bytes(b"not accepted")
    missing = tmp_path / "missing.wav"

    assert controller.request_start(None, None, True) is False
    assert view.errors[-1] == ("提示", "请先选择 MP3 或 WAV 音频文件")
    assert controller.state is UiState.IDLE
    assert runner.jobs == [] and view.opened_dialogs == []

    assert controller.request_start(mp4, None, True) is False
    assert view.errors[-1][0] == "不支持的音频格式"
    assert controller.state is UiState.IDLE
    assert view.opened_dialogs == []

    assert controller.request_start(missing, None, True) is False
    assert view.errors[-1][0] == "音频文件不可用"
    assert controller.state is UiState.IDLE
    assert view.opened_dialogs == []
    assert fake.calls == []
    assert existing_audio.exists()


def test_start_overwrite_confirmation_happens_before_download_prompt(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    audio = make_audio(tmp_path)
    target = tmp_path / "audio.srt"
    target.write_text("existing subtitle", encoding="utf-8")

    # Decline overwrite: no download dialog, no job, file untouched.
    view.actions.clear()
    view.overwrite_answer = False
    assert controller.request_start(audio, None, True) is False
    assert view.overwrite_calls == [target]
    assert view.actions == ["confirm_overwrite"]
    assert view.opened_dialogs == []
    assert runner.jobs == []
    assert controller.state is UiState.IDLE
    assert target.read_text(encoding="utf-8") == "existing subtitle"
    assert any("已取消覆盖已有字幕" in text for text in view.log_texts())

    # Accept overwrite: overwrite confirmation comes before opening the download flow.
    view.overwrite_answer = True
    view.actions.clear()
    assert controller.request_start(audio, None, True) is True
    assert view.overwrite_calls == [target, target]
    assert view.actions[0] == "confirm_overwrite"
    assert view.actions.index("confirm_overwrite") < view.actions.index("open_download_dialog")
    assert view.opened_dialogs == [(1, "Qwen3-ASR-1.7B", "B")]
    assert controller.state is UiState.DOWNLOADING
    assert runner.jobs and controller.download_phase == "planning"

    # Cancel the flow cleanly.
    assert controller.cancel_download(1) is True
    assert controller.state is UiState.IDLE


def test_start_with_local_model_skips_download_and_starts_processing(tmp_path):
    started: list[JobConfig] = []

    def processing_work(job, emit, cancel):
        started.append(job)
        emit(DoneEvent(message="完成"))

    paths, fake, manager, runner, view, controller = setup_local_06(
        tmp_path, processing_work=processing_work
    )
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）"]
    assert view.selected_model_id == "qwen3-asr-0.6b"

    audio = make_audio(tmp_path)
    output_dir = tmp_path / "custom" / "subs"  # does not exist yet
    assert controller.request_start(audio, output_dir, True) is True

    assert output_dir.is_dir()  # prepare_output_target creates the chosen directory
    assert view.overwrite_calls == []
    assert view.opened_dialogs == []  # no download flow for a local model
    assert controller.state is UiState.PROCESSING
    assert len(runner.jobs) == 1
    assert started == []

    runner.run_all()
    pump_events(controller)
    assert len(started) == 1
    job = started[0]
    assert job.audio_path == audio
    assert job.output_dir == output_dir
    assert job.model_id == "qwen3-asr-0.6b"
    assert job.keep_comma_period is True
    assert controller.state is UiState.IDLE
    assert view.progress[-1] == ("done", 1, 1, "完成")


def test_processing_cancel_and_error_restore_idle(tmp_path):
    def cancellable_work(job, emit, cancel):
        emit(StageEvent(stage="asr", message="处理中", step=1, total_steps=2))
        if cancel.is_set():
            emit(CancelledEvent(stage="asr"))
            return
        emit(DoneEvent(message="不应完成"))

    _paths, fake, manager, runner, view, controller = setup_local_06(
        tmp_path, processing_work=cancellable_work
    )
    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is True
    assert controller.state is UiState.PROCESSING
    clears_before = view.progress_clear_count

    assert controller.cancel_current() is True
    assert view.statuses[-1] == "正在取消处理…"
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert view.statuses[-1] == "已取消处理"
    assert view.progress_clear_count == clears_before + 1
    assert any("已取消处理" in text for text in view.log_texts("WARNING"))
    assert view.errors == []

    # Error path in a second controller.
    def failing_work(job, emit, cancel):
        raise RuntimeError("模拟处理异常")

    _p2, _f2, _m2, runner2, view2, controller2 = setup_local_06(
        tmp_path / "second", processing_work=failing_work
    )
    audio2 = make_audio(tmp_path / "second")
    assert controller2.request_start(audio2, None, True) is True
    clears_before = view2.progress_clear_count
    runner2.run_all()
    pump_events(controller2)

    assert controller2.state is UiState.IDLE
    assert view2.state is UiState.IDLE
    assert view2.errors[-1] == ("处理失败", "模拟处理异常")
    assert view2.statuses[-1] == "处理失败"
    assert view2.progress_clear_count == clears_before + 1
    assert any("模拟处理异常" in text for text in view2.log_texts("ERROR"))


def test_oom_error_returns_to_ui_with_lightweight_model_hint(tmp_path):
    from voice2srt.core.errors import ModelOutOfMemoryError
    from voice2srt.inference_runtime import oom_message

    def oom_work(job, emit, cancel):
        raise ModelOutOfMemoryError(oom_message("语音识别", "qwen3-asr-1.7b"))

    _paths, _fake, _manager, runner, view, controller = setup_local_06(
        tmp_path, processing_work=oom_work
    )
    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is True
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE
    assert view.state is UiState.IDLE
    assert view.errors[-1][0] == "处理失败"
    message = view.errors[-1][1]
    assert "显存不足" in message
    assert "改用更轻量的本地模型" in message
    assert "CPU 模式" in message
    assert "qwen3-asr-1.7b" in message
    assert view.statuses[-1] == "处理失败"
    assert any("显存不足" in text for text in view.log_texts("ERROR"))


def test_flow_b_cancel_confirmation_never_starts_processing(tmp_path):
    started: list[JobConfig] = []

    def processing_work(job, emit, cancel):
        started.append(job)
        emit(DoneEvent(message="完成"))

    _paths, fake, manager, runner, view, controller = make_controller(
        tmp_path, processing_work=processing_work
    )
    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is True
    runner.run_all()
    pump_events(controller)
    assert controller.download_phase == "confirming"

    assert controller.cancel_download(1) is True
    assert controller.state is UiState.IDLE
    assert view.closed_dialogs == [1]
    assert view.selected_model_id == "qwen3-asr-1.7b"  # trigger B keeps the chosen model
    assert fake.calls == []
    assert runner.jobs == []
    assert started == []
    assert manager.is_model_local("qwen3-asr-1.7b") is False
    assert view.errors == []


def test_flow_b_error_then_retry_success_still_auto_starts(tmp_path):
    started: list[JobConfig] = []

    def processing_work(job, emit, cancel):
        started.append(job)
        emit(DoneEvent(message="完成（重试后）"))

    _paths, fake, manager, runner, view, controller = make_controller(
        tmp_path, processing_work=processing_work
    )
    fake.fail_components = {"qwen3-asr-1.7b"}
    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is True
    runner.run_all()
    pump_events(controller)
    assert controller.confirm_download(1) is True
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.DOWNLOADING
    assert controller.download_phase == "failed"
    assert view.download_errors
    assert runner.jobs == []
    assert started == []

    fake.fail_components = set()
    assert controller.retry_download(1) is True
    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.PROCESSING
    assert manager.is_model_local("qwen3-asr-1.7b") is True
    assert len(runner.jobs) == 1
    runner.run_all()
    pump_events(controller)
    assert controller.state is UiState.IDLE
    assert len(started) == 1 and started[0].model_id == "qwen3-asr-1.7b"
    assert view.statuses[-1] == "完成（重试后）"
    assert view.closed_dialogs == [1]


def test_flow_b_config_change_during_download_does_not_autostart_removed_model(tmp_path):
    started: list[JobConfig] = []

    def processing_work(job, emit, cancel):
        started.append(job)
        emit(DoneEvent(message="不应运行"))

    paths, fake, manager, runner, view, controller = make_controller(
        tmp_path, processing_work=processing_work
    )
    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is True
    runner.run_all()
    pump_events(controller)
    assert controller.confirm_download(1) is True
    assert len(runner.jobs) == 1  # download worker queued

    # While the (fake) download is running, the user disables 1.7B in models.toml.
    write_config(paths, disable_model_block(DEFAULT_TEMPLATE_TEXT, "qwen3-asr-1.7b"))

    runner.run_all()
    pump_events(controller)

    assert controller.state is UiState.IDLE  # no auto-start for the removed model
    assert view.state is UiState.IDLE
    assert runner.jobs == []
    assert started == []
    assert view.closed_dialogs == [1]
    assert view.errors[-1] == ("模型配置已变化", CONFIG_CHANGED_MESSAGE)
    assert view.statuses[-1] == "模型已下载，但模型配置已变化，未自动开始生成"
    assert view.labels == ["Qwen3-ASR-0.6B"]
    assert view.selected_model_id == "qwen3-asr-0.6b"
    assert manager.component_status("qwen3-asr-1.7b").ready is True  # files are still installed
    assert any("原选择已不在模型清单中，已切换为 qwen3-asr-0.6b" in text for text in view.log_texts("WARNING"))


# ---------------------------------------------------------------------------
# config hot reload, errors, empty catalog
# ---------------------------------------------------------------------------


def test_config_only_add_model_visible_on_dropdown_reload(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    added = model_block(
        "qwen3-asr-0.6b-alt",
        "Qwen3-ASR-0.6B Alt",
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
        sort_order=5,
    )
    write_config(paths, DEFAULT_TEMPLATE_TEXT + "\n" + added)

    result = controller.reload_before_dropdown()

    assert result is not None and result.reloaded is True
    assert [o.id for o in view.options] == [
        "qwen3-asr-0.6b-alt",
        "qwen3-asr-1.7b",
        "qwen3-asr-0.6b",
    ]
    assert view.labels[0] == "Qwen3-ASR-0.6B Alt"
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert controller.state is UiState.IDLE
    assert view.opened_dialogs == []

    # Unchanged file uses the cache (reloaded=False) but still refreshes the view.
    second = controller.reload_before_dropdown()
    assert second is not None and second.reloaded is False
    assert [o.id for o in view.options] == [
        "qwen3-asr-0.6b-alt",
        "qwen3-asr-1.7b",
        "qwen3-asr-0.6b",
    ]


def test_disabling_selected_model_on_reload_switches_selection_with_message(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    write_config(paths, disable_model_block(DEFAULT_TEMPLATE_TEXT, "qwen3-asr-1.7b"))

    result = controller.reload_before_dropdown()

    assert result is not None and result.reloaded is True
    assert result.selection_changed is True
    assert manager.selected_model_id == "qwen3-asr-0.6b"
    assert view.selected_model_id == "qwen3-asr-0.6b"
    assert view.labels == ["Qwen3-ASR-0.6B"]
    expected = "原选择已不在模型清单中，已切换为 qwen3-asr-0.6b"
    assert view.statuses[-1] == expected
    assert expected in view.log_texts("WARNING")


def test_item_errors_config_error_bar_and_recovery(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    broken = model_block("broken", "Broken", ["missing-component", "qwen3-forced-aligner-0.6b"])
    write_config(paths, DEFAULT_TEMPLATE_TEXT + "\n" + broken)

    result = controller.reload_before_dropdown()
    assert result is not None and result.reloaded is True
    assert view.last_config_error is None
    assert len(view.last_messages) == 1
    assert "模型配置错误" in view.last_messages[0]
    assert "引用的组件不存在或定义无效" in view.last_messages[0]
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]
    assert controller.state is UiState.IDLE

    # Fatal syntax error: previous catalog retained, error bar explains fallback.
    bad = "schema_version = 1\nthis is not valid toml ["
    write_config(paths, bad)
    fatal = controller.reload_before_dropdown()
    assert fatal is not None and fatal.fallback_used is True
    assert view.last_config_error is not None
    assert view.last_messages[0].startswith("模型配置错误：")
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]
    assert any("模型配置错误" in text for text in view.log_texts("ERROR"))
    assert controller.state is UiState.IDLE
    assert paths.models_config_path.read_text(encoding="utf-8") == bad

    # Fixing the file (still with an item error) clears the fatal error but keeps the item issue.
    write_config(paths, DEFAULT_TEMPLATE_TEXT + "\n" + broken)
    recovered = controller.reload_before_dropdown()
    assert recovered is not None and recovered.fallback_used is False
    assert view.last_config_error is None
    assert len(view.last_messages) == 1

    # Clean file clears the issue bar entirely.
    write_config(paths, DEFAULT_TEMPLATE_TEXT)
    clean = controller.reload_before_dropdown()
    assert clean is not None and clean.reloaded is True
    assert view.last_messages == ()
    assert view.last_config_error is None


def test_empty_enabled_catalog_disables_start_and_recovers(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    components_only = DEFAULT_TEMPLATE_TEXT.split("[[models]]")[0]
    write_config(paths, components_only)

    result = controller.reload_before_dropdown()
    assert result is not None and result.selection_changed is True
    assert view.options == ()
    assert view.selected_model_id is None
    assert view.model_statuses[-1] == (None, False, EMPTY_CATALOG_MESSAGE)
    assert view.statuses[-1] == EMPTY_CATALOG_MESSAGE
    assert view.last_messages == ()
    assert controller.state is UiState.IDLE

    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is False
    assert view.errors[-1] == ("无法开始", EMPTY_CATALOG_MESSAGE)
    assert controller.state is UiState.IDLE
    assert runner.jobs == []
    assert view.opened_dialogs == []

    write_config(paths, DEFAULT_TEMPLATE_TEXT)
    restored = controller.reload_before_dropdown()
    assert restored is not None and restored.selection_changed is True
    assert view.labels == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]
    assert view.selected_model_id == "qwen3-asr-1.7b"
    assert controller.state is UiState.IDLE


def test_refresh_models_forces_reload_and_is_ignored_while_busy(tmp_path):
    paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    added = model_block(
        "added",
        "Added",
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
        sort_order=1,
    )
    write_config(paths, DEFAULT_TEMPLATE_TEXT + "\n" + added)

    result = controller.refresh_models_requested()
    assert result is not None and result.reloaded is True
    assert [o.id for o in view.options][0] == "added"
    assert view.statuses[-1] == "模型列表已刷新"

    # Start a download flow; refresh/reload requests are ignored while busy.
    assert controller.select_model_requested("qwen3-asr-0.6b") is True
    assert controller.state is UiState.DOWNLOADING
    dialogs_before = list(view.opened_dialogs)
    models_before = list(view.models)
    assert controller.refresh_models_requested() is None
    assert controller.reload_before_dropdown() is None
    assert view.opened_dialogs == dialogs_before
    assert view.models == models_before
    assert controller.download_phase == "planning"
    controller.cancel_download(1)
    assert controller.state is UiState.IDLE


# ---------------------------------------------------------------------------
# shutdown
# ---------------------------------------------------------------------------


def test_shutdown_cancels_active_work_and_ignores_late_events(tmp_path):
    observations = []

    def processing_work(job, emit, cancel):
        observations.append(("started_cancelled", cancel.is_set()))
        emit(DoneEvent(message="late done after shutdown"))

    _paths, fake, manager, runner, view, controller = setup_local_06(
        tmp_path, processing_work=processing_work
    )
    audio = make_audio(tmp_path)
    assert controller.request_start(audio, None, True) is True
    assert controller.state is UiState.PROCESSING
    states_before = list(view.states)
    statuses_before = list(view.statuses)
    assert len(runner.jobs) == 1

    controller.shutdown()
    assert runner.shutdown_called is True
    assert runner.shutdown_timeouts == [2.0]

    # Late worker output after shutdown must not mutate the view or state.
    runner.run_all()
    pump_events(controller)
    assert observations == [("started_cancelled", True)]
    assert view.states == states_before
    assert view.statuses == statuses_before
    assert controller.state is UiState.PROCESSING  # no further UI transitions after shutdown

    # Calling shutdown again is harmless.
    controller.shutdown()
    assert len(runner.shutdown_timeouts) == 1


def test_cancel_download_with_stale_flow_id_or_no_flow_is_noop(tmp_path):
    _paths, fake, manager, runner, view, controller = make_controller(tmp_path)
    assert controller.cancel_download(99) is False
    assert controller.confirm_download(99) is False
    assert controller.retry_download(99) is False
    assert controller.cancel_current() is False
    assert controller.state is UiState.IDLE
    assert controller.active_flow_id is None and controller.download_phase is None
