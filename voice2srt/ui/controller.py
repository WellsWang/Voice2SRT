"""UI-agnostic application controller for model selection/download and the M3 task flow.

The controller is driven by Tk callbacks and worker events on the main thread.
Workers only put immutable events into ``event_queue``; ``handle_event`` is
always called on the UI thread (via :class:`QueuePump` in the real app, or
directly in tests). A ``AppView`` implementation (Tk main window or a fake in
tests) receives every high-level UI update.

By default the PROCESSING state runs :class:`voice2srt.pipeline.TranscriptionPipeline`
(the real audio → SRT pipeline); tests may inject ``processing_work`` or a
pipeline instance to keep flows deterministic.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from voice2srt.config import AppConfig, DownloadConfig
from voice2srt.core.errors import (
    DownloadCancelled,
    ModelDownloadError,
    ModelNotFoundError,
    OutputPathError,
    ProcessingCancelled,
)
from voice2srt.core.events import (
    CancelledEvent,
    DoneEvent,
    DownloadProgressEvent,
    ErrorEvent,
    LogEvent,
    ProgressEvent,
    StageEvent,
)
from voice2srt.core.models import ComponentSpec, JobConfig
from voice2srt.core.state import UiState
from voice2srt.models.catalog_loader import IssueLevel
from voice2srt.models.installer import InstallPlan
from voice2srt.models.manager import (
    EMPTY_CATALOG_MESSAGE,
    DownloadResult,
    ModelManager,
    ModelOption,
    ReloadResult,
)
from voice2srt.paths import is_supported_audio, prepare_output_target
from voice2srt.pipeline import TranscriptionPipeline
from voice2srt.ui.runner import BackgroundRunner, ThreadRunner

_SOURCE_LABELS = {"modelscope": "ModelScope", "huggingface": "Hugging Face"}
NOTE_SELECTION = "下载完成后即可离线使用；现在不会开始转写。"
NOTE_START = "下载完成后将自动开始生成字幕。"
CONFIG_CHANGED_MESSAGE = (
    "模型配置已变化，原模型不再可用，未自动开始生成；请重新选择模型后点击“开始生成”。"
)


@dataclass(frozen=True)
class DownloadComponentInfo:
    component_id: str
    version: str
    size_bytes: int | None = None


@dataclass(frozen=True)
class DownloadConfirmInfo:
    """Everything the confirmation UI needs to describe a pending download."""

    flow_id: int
    model_id: str
    model_name: str
    origin: str  # "A" = dropdown selection; "B" = start button needs the model
    missing_components: tuple[DownloadComponentInfo, ...]
    total_bytes: int | None
    destination: Path
    source_text: str
    note: str


@runtime_checkable
class AppView(Protocol):
    """High-level view contract implemented by Tk MainWindow and test fakes."""

    def show_state(self, state: UiState) -> None: ...

    def show_models(self, options: tuple[ModelOption, ...], selected_model_id: str | None) -> None: ...

    def show_model_status(self, label: str | None, is_local: bool, message: str | None) -> None: ...

    def show_catalog_messages(self, messages: tuple[str, ...], *, config_error: str | None) -> None: ...

    def set_status(self, text: str) -> None: ...

    def append_log(self, text: str, level: str = "INFO") -> None: ...

    def update_progress(self, stage: str, current: int, total: int, message: str) -> None: ...

    def clear_progress(self) -> None: ...

    def open_download_dialog(self, flow_id: int, model_name: str, origin: str) -> None: ...

    def show_download_plan(self, info: DownloadConfirmInfo) -> None: ...

    def show_download_downloading(self, flow_id: int, total_bytes: int | None) -> None: ...

    def update_download_progress(self, flow_id: int, event: DownloadProgressEvent) -> None: ...

    def show_download_cancelling(self, flow_id: int, message: str) -> None: ...

    def show_download_error(
        self, flow_id: int, message: str, downloaded_bytes: int, total_bytes: int | None
    ) -> None: ...

    def close_download_dialog(self, flow_id: int) -> None: ...

    def confirm_overwrite(self, path: Path) -> bool: ...

    def show_error(self, title: str, message: str) -> None: ...

    def show_info(self, title: str, message: str) -> None: ...

    def show_output_ready(self, path: Path | None) -> None: ...


@dataclass
class _DownloadFlow:
    flow_id: int
    model_id: str
    model_name: str
    origin: str
    previous_model_id: str | None
    job_config: JobConfig | None
    missing: tuple[ComponentSpec, ...]
    cancel_event: threading.Event = field(default_factory=threading.Event)
    phase: str = "planning"  # planning | confirming | downloading | cancelling | failed
    confirm_info: DownloadConfirmInfo | None = None
    total_bytes: int | None = None
    max_downloaded: int = 0
    cancelling: bool = False


@dataclass(frozen=True)
class _PlanReady:
    flow_id: int
    plan: InstallPlan | None
    error: str | None


@dataclass(frozen=True)
class _DownloadSucceeded:
    flow_id: int
    result: DownloadResult


@dataclass(frozen=True)
class _DownloadFailed:
    flow_id: int
    message: str


@dataclass(frozen=True)
class _DownloadCancelledInternal:
    flow_id: int


ProcessingWork = Callable[[JobConfig, Callable[[object], None], threading.Event], None]


class AppController:
    """State machine and orchestration behind the main window."""

    def __init__(
        self,
        manager: ModelManager,
        view: AppView,
        *,
        runner: BackgroundRunner | None = None,
        download_config: DownloadConfig | None = None,
        processing_work: ProcessingWork | None = None,
        event_queue: "queue.Queue[Any] | None" = None,
        config: AppConfig | None = None,
        pipeline: TranscriptionPipeline | None = None,
    ) -> None:
        self.manager = manager
        self.view = view
        self._events: "queue.Queue[Any]" = event_queue if event_queue is not None else queue.Queue()
        self._runner: BackgroundRunner = runner if runner is not None else ThreadRunner()
        self._download_config = download_config if download_config is not None else DownloadConfig()
        self.config = (
            config
            if config is not None
            else AppConfig(paths=manager.paths, download=self._download_config)
        )
        self._pipeline: TranscriptionPipeline | None = pipeline
        if processing_work is None:
            if self._pipeline is None:
                self._pipeline = TranscriptionPipeline(manager, self.config)
            processing_work = self._pipeline.run
        self._processing_work: ProcessingWork = processing_work

        self.state: UiState = UiState.IDLE
        self._flow: _DownloadFlow | None = None
        self._flow_counter = 0
        self._job: JobConfig | None = None
        self._processing_cancel: threading.Event | None = None
        self._last_output_path: Path | None = None
        self._closed = False

        last = manager.last_reload
        if last is not None:
            self._apply_reload_result(last, log_events=True)
        else:
            self._refresh_models_view()
        self._set_state(UiState.IDLE)
        self.view.set_status("就绪")
        self.view.show_output_ready(None)

    # ------------------------------------------------------------- properties

    @property
    def event_queue(self) -> "queue.Queue[Any]":
        return self._events

    @property
    def active_flow_id(self) -> int | None:
        return None if self._flow is None else self._flow.flow_id

    @property
    def download_phase(self) -> str | None:
        return None if self._flow is None else self._flow.phase

    @property
    def active_download_info(self) -> DownloadConfirmInfo | None:
        return None if self._flow is None else self._flow.confirm_info

    @property
    def current_job(self) -> JobConfig | None:
        return self._job

    @property
    def last_output_path(self) -> Path | None:
        return self._last_output_path

    # ------------------------------------------------------------- UI callbacks

    def reload_before_dropdown(self) -> ReloadResult | None:
        """Refresh catalog/local state before showing the dropdown (IDLE only)."""
        if self.state is not UiState.IDLE or self._closed:
            return None
        result = self.manager.reload(force=False)
        self._apply_reload_result(result, log_events=result.reloaded)
        if result.selection_message:
            self.view.set_status(result.selection_message)
        return result

    def refresh_models_requested(self) -> ReloadResult | None:
        """Handle the explicit '刷新模型列表' button (force re-read, IDLE only)."""
        if self.state is not UiState.IDLE or self._closed:
            return None
        result = self.manager.reload(force=True)
        self._apply_reload_result(result, log_events=True)
        if result.selection_message:
            self.view.set_status(result.selection_message)
        elif result.config_error:
            self.view.set_status("模型配置有误，已保留上一次有效清单")
        else:
            self.view.set_status("模型列表已刷新")
        return result

    def select_model_requested(self, model_id: str) -> bool:
        """Handle a dropdown choice (trigger point A for non-local models)."""
        if self.state is not UiState.IDLE or self._closed:
            self._refresh_models_view()  # snap the combobox back to the real selection
            return False

        reload_result = self.manager.reload(force=False)
        self._apply_reload_result(reload_result, log_events=reload_result.reloaded)

        model = self.manager.snapshot.get_enabled_model(model_id)
        if model is None:
            self._refresh_models_view()
            self.view.set_status("所选模型已不在当前模型清单中")
            self._log("所选模型已不在当前模型清单中", "WARNING")
            return False

        previous = self.manager.selected_model_id
        self.manager.select_model(model_id)
        # Reflect the new model_id in the view immediately (the combobox may have
        # snapped back during the reload above); selection is tracked by id.
        self._refresh_models_view()

        if not self.manager.is_model_local(model_id):
            self._begin_download_flow(
                model_id=model_id,
                origin="A",
                previous_model_id=previous,
                job_config=None,
            )
            return True

        self.view.set_status("本地模型已就绪，可离线使用")
        self._log(f"已选择模型：{self.manager.model_label(model_id)}")
        return True

    def request_start(
        self,
        audio_path: Path | str | None,
        output_dir: Path | str | None,
        keep_punctuation: bool,
    ) -> bool:
        """Handle '开始生成': validate inputs, confirm overwrite, then start/download."""
        if self.state is not UiState.IDLE or self._closed:
            return False

        if audio_path is None or not str(audio_path).strip():
            self.view.show_error("提示", "请先选择 MP3 或 WAV 音频文件")
            self.view.set_status("请先选择音频文件")
            return False

        audio = Path(audio_path)
        out_dir = Path(output_dir) if output_dir is not None and str(output_dir).strip() else None

        if not is_supported_audio(audio):
            self.view.show_error("不支持的音频格式", "仅支持 MP3 或 WAV 音频文件。")
            self.view.set_status("仅支持 MP3 或 WAV 音频文件")
            return False
        try:
            readable = audio.is_file()
        except OSError:
            readable = False
        if not readable:
            self.view.show_error("音频文件不可用", f"音频文件不存在或无法读取：\n{audio}")
            self.view.set_status("音频文件不存在或不可读")
            return False

        # Order per design 11.3: path checks → overwrite confirmation → catalog/model check.
        try:
            target = prepare_output_target(
                audio,
                out_dir,
                confirm_overwrite=self.view.confirm_overwrite,
            )
        except OutputPathError as exc:
            self.view.show_error("输出路径错误", str(exc))
            self._log(f"输出路径错误：{exc}", "ERROR")
            return False
        if target is None:
            self.view.set_status("已取消：未覆盖已有字幕")
            self._log("已取消覆盖已有字幕，未开始任务")
            return False

        reload_result = self.manager.reload(force=False)
        self._apply_reload_result(reload_result, log_events=reload_result.reloaded)

        model_id = self.manager.selected_model_id
        if model_id is None:
            self.view.show_error("无法开始", EMPTY_CATALOG_MESSAGE)
            self.view.set_status(EMPTY_CATALOG_MESSAGE)
            return False

        job = JobConfig(
            audio_path=audio,
            output_dir=out_dir,
            model_id=model_id,
            keep_comma_period=bool(keep_punctuation),
        )
        missing = self.manager.missing_components(model_id)
        if missing:
            self._begin_download_flow(
                model_id=model_id,
                origin="B",
                previous_model_id=model_id,
                job_config=job,
            )
            return True

        self._start_processing(job)
        return True

    def confirm_download(self, flow_id: int) -> bool:
        """User clicked '下载' in the confirmation view."""
        flow = self._flow
        if (
            flow is None
            or flow.flow_id != flow_id
            or flow.phase != "confirming"
            or self.state is not UiState.DOWNLOADING
        ):
            return False
        flow.phase = "downloading"
        flow.cancel_event = threading.Event()
        flow.cancelling = False
        flow.max_downloaded = 0
        self.view.show_download_downloading(flow.flow_id, flow.total_bytes)
        self.view.set_status(f"正在下载模型：{flow.model_name}…")
        self._log(f"确认下载模型：{flow.model_name}（{flow.model_id}）")
        self._submit_download_job(flow)
        return True

    def retry_download(self, flow_id: int) -> bool:
        """User clicked '重试' in the download error view."""
        flow = self._flow
        if (
            flow is None
            or flow.flow_id != flow_id
            or flow.phase != "failed"
            or self.state is not UiState.DOWNLOADING
        ):
            return False
        flow.phase = "downloading"
        flow.cancel_event = threading.Event()
        flow.cancelling = False
        flow.max_downloaded = 0
        self.view.show_download_downloading(flow.flow_id, flow.total_bytes)
        self.view.set_status(f"正在重试下载模型：{flow.model_name}…")
        self._log(f"重试下载模型：{flow.model_name}")
        self._submit_download_job(flow)
        return True

    def cancel_download(self, flow_id: int) -> bool:
        """Cancel planning/confirmation immediately or signal a running download."""
        flow = self._flow
        if flow is None or flow.flow_id != flow_id:
            return False

        if flow.phase in ("planning", "confirming", "failed"):
            self._abort_flow(
                flow,
                status_text="已取消下载模型，模型未安装",
                log_text="已取消模型下载",
            )
            return True

        if flow.phase == "downloading":
            flow.cancel_event.set()
            flow.cancelling = True
            flow.phase = "cancelling"
            self.view.show_download_cancelling(flow.flow_id, "正在取消下载…")
            self.view.set_status("正在取消模型下载…")
            self._log("正在取消模型下载…")
            return True

        if flow.phase == "cancelling":
            flow.cancel_event.set()
            return True
        return False

    def cancel_current(self) -> bool:
        """Main-window '取消' button: cancels processing or the active download."""
        if self.state is UiState.PROCESSING:
            if self._processing_cancel is not None and not self._processing_cancel.is_set():
                self._processing_cancel.set()
                self.view.set_status("正在取消处理…")
                self._log("正在取消处理…")
            return True
        if self.state is UiState.DOWNLOADING and self._flow is not None:
            return self.cancel_download(self._flow.flow_id)
        return False

    def shutdown(self) -> None:
        """Best-effort cancellation on application exit (safe to call repeatedly)."""
        if self._closed:
            return
        self._closed = True
        if self._processing_cancel is not None:
            self._processing_cancel.set()
        if self._flow is not None:
            self._flow.cancel_event.set()
        self._runner.shutdown(timeout=2.0)

    # ------------------------------------------------------------- flow start

    def _begin_download_flow(
        self,
        *,
        model_id: str,
        origin: str,
        previous_model_id: str | None,
        job_config: JobConfig | None,
    ) -> None:
        model = self.manager.get_model(model_id)
        missing = self.manager.missing_components(model_id)
        if not missing:
            # Local state changed between checks: no download needed.
            self._refresh_models_view()
            if origin == "B" and job_config is not None:
                self._set_state(UiState.IDLE)
                self._start_processing(job_config)
            else:
                self.view.set_status("本地模型已就绪，可离线使用")
            return

        self._flow_counter += 1
        flow = _DownloadFlow(
            flow_id=self._flow_counter,
            model_id=model_id,
            model_name=model.display_name,
            origin=origin,
            previous_model_id=previous_model_id,
            job_config=job_config,
            missing=missing,
        )
        self._flow = flow
        self._set_state(UiState.DOWNLOADING)
        self.view.open_download_dialog(flow.flow_id, flow.model_name, origin)
        self.view.set_status(f"正在获取 {flow.model_name} 的下载信息…")
        self._log(
            f"准备下载模型：{flow.model_name}（缺失 {len(missing)} 个组件："
            + ", ".join(c.id for c in missing)
            + "）"
        )
        self._submit_plan_job(flow)

    def _submit_plan_job(self, flow: _DownloadFlow) -> None:
        flow_id = flow.flow_id
        model_id = flow.model_id

        def work() -> None:
            try:
                plan = self.manager.estimate_download(model_id)
            except Exception as exc:  # noqa: BLE001 - shown as "size unknown"
                self._events.put(_PlanReady(flow_id, None, str(exc) or type(exc).__name__))
            else:
                self._events.put(_PlanReady(flow_id, plan, None))

        self._runner.submit(work)

    def _submit_download_job(self, flow: _DownloadFlow) -> None:
        flow_id = flow.flow_id
        model_id = flow.model_id
        cancel_event = flow.cancel_event

        def work() -> None:
            try:
                result = self.manager.download_model(
                    model_id,
                    cancel_event=cancel_event,
                    progress_callback=self._events.put,
                )
            except DownloadCancelled:
                self._events.put(_DownloadCancelledInternal(flow_id))
            except Exception as exc:  # noqa: BLE001 - surfaced to the user
                self._events.put(_DownloadFailed(flow_id, str(exc) or type(exc).__name__))
            else:
                self._events.put(_DownloadSucceeded(flow_id, result))

        self._runner.submit(work)

    def _start_processing(self, job: JobConfig) -> bool:
        if self.state is not UiState.IDLE:
            return False
        self._set_state(UiState.PROCESSING)
        self._job = job
        cancel_event = threading.Event()
        self._processing_cancel = cancel_event
        self.view.clear_progress()
        self.view.set_status(f"开始处理：{job.audio_path.name}（模型 {job.model_id}）")
        self._log(
            f"开始处理：{job.audio_path}（模型 {job.model_id}，"
            f"保留标点={'是' if job.keep_comma_period else '否'}）"
        )
        processing_work = self._processing_work
        events = self._events

        def work() -> None:
            try:
                processing_work(job, events.put, cancel_event)
            except ProcessingCancelled:
                events.put(CancelledEvent(stage="processing"))
            except Exception as exc:  # noqa: BLE001
                events.put(ErrorEvent(message=str(exc) or type(exc).__name__, error_type=type(exc).__name__))

        self._runner.submit(work)
        return True

    # ------------------------------------------------------------- worker events

    def handle_event(self, event: Any) -> None:
        """Process one worker event (must be called on the UI thread)."""
        if self._closed:
            return
        if isinstance(event, DownloadProgressEvent):
            self._on_download_progress(event)
        elif isinstance(event, StageEvent):
            if self.state is UiState.PROCESSING:
                if event.message:
                    self.view.set_status(event.message)
                    self._log(event.message)
        elif isinstance(event, ProgressEvent):
            if self.state is UiState.PROCESSING:
                self.view.update_progress(event.stage, event.current, event.total, event.message)
                self.view.set_status(event.message or f"处理中 {event.current}/{event.total}")
        elif isinstance(event, LogEvent):
            self.view.append_log(event.message, event.level)
        elif isinstance(event, DoneEvent):
            if self.state is UiState.PROCESSING:
                self._finish_processing_done(event)
        elif isinstance(event, CancelledEvent):
            if self.state is UiState.PROCESSING:
                self._finish_processing_cancelled(event)
        elif isinstance(event, ErrorEvent):
            if self.state is UiState.PROCESSING:
                self._finish_processing_error(event)
        elif isinstance(event, _PlanReady):
            self._on_plan_ready(event)
        elif isinstance(event, _DownloadFailed):
            self._on_download_failed(event)
        elif isinstance(event, _DownloadSucceeded):
            self._on_download_succeeded(event)
        elif isinstance(event, _DownloadCancelledInternal):
            self._on_download_cancelled(event)

    def _flow_matches(self, flow_id: int) -> _DownloadFlow | None:
        flow = self._flow
        if flow is None or flow.flow_id != flow_id:
            return None
        return flow

    def _on_plan_ready(self, event: _PlanReady) -> None:
        flow = self._flow_matches(event.flow_id)
        if flow is None or flow.phase != "planning":
            return
        plan = event.plan if event.error is None else None
        if event.error is not None:
            self._log(f"无法获取下载大小：{event.error}；确认框将显示“大小未知”", "WARNING")
        info = self._build_confirm_info(flow, plan)
        flow.confirm_info = info
        flow.total_bytes = info.total_bytes
        flow.phase = "confirming"
        self.view.show_download_plan(info)
        self.view.set_status(f"等待确认下载模型：{flow.model_name}")

    def _on_download_progress(self, event: DownloadProgressEvent) -> None:
        flow = self._flow
        if flow is None or self.state is not UiState.DOWNLOADING:
            return
        if flow.phase not in ("downloading", "cancelling"):
            return
        flow.max_downloaded = max(flow.max_downloaded, event.overall_bytes_downloaded)
        if flow.total_bytes is None:
            flow.total_bytes = event.overall_bytes_total
        self.view.update_download_progress(flow.flow_id, event)

    def _on_download_failed(self, event: _DownloadFailed) -> None:
        flow = self._flow_matches(event.flow_id)
        if flow is None or flow.phase not in ("downloading", "cancelling"):
            return
        if flow.cancelling:
            self._abort_flow(flow, status_text="已取消下载，模型未安装", log_text="已取消模型下载")
            return
        flow.phase = "failed"
        self.view.show_download_error(
            flow.flow_id, event.message, flow.max_downloaded, flow.total_bytes
        )
        self.view.set_status("模型下载失败，可重试或取消")
        self._log(f"模型下载失败：{event.message}", "ERROR")

    def _on_download_cancelled(self, event: _DownloadCancelledInternal) -> None:
        flow = self._flow_matches(event.flow_id)
        if flow is None:
            return
        self._abort_flow(flow, status_text="已取消下载，模型未安装", log_text="已取消模型下载")

    def _on_download_succeeded(self, event: _DownloadSucceeded) -> None:
        flow = self._flow_matches(event.flow_id)
        if flow is None or flow.phase not in ("downloading", "cancelling"):
            return
        if flow.cancelling:
            # The user asked to cancel just as the install finished. Keep the
            # installed files (local state refreshes) but do not auto-continue.
            self._abort_flow(
                flow,
                status_text="已取消后续操作，本地模型状态已刷新",
                log_text="下载已完成但已按用户要求取消后续操作",
            )
            return

        finished = flow
        self._flow = None
        self.view.close_download_dialog(finished.flow_id)

        reload_result = self.manager.reload(force=False)
        self._apply_reload_result(reload_result, log_events=True)
        self._set_state(UiState.IDLE)

        still_enabled = self.manager.snapshot.get_enabled_model(finished.model_id) is not None
        is_local = still_enabled and self.manager.is_model_local(finished.model_id)

        if finished.origin == "B":
            if finished.job_config is not None and still_enabled and is_local:
                self._log(f"模型 {finished.model_name} 已就绪（本地）")
                self._start_processing(finished.job_config)
            else:
                self._refresh_models_view()
                self.view.set_status("模型已下载，但模型配置已变化，未自动开始生成")
                self._log(CONFIG_CHANGED_MESSAGE, "WARNING")
                self.view.show_error("模型配置已变化", CONFIG_CHANGED_MESSAGE)
        else:
            self._refresh_models_view()
            if still_enabled and is_local:
                self.view.set_status("模型已就绪，可离线使用")
                self._log(f"模型 {finished.model_name} 下载完成，已就绪（本地）")
            else:
                message = reload_result.selection_message or "模型已下载，但当前模型清单已变化"
                self.view.set_status(message)
                self._log(message, "WARNING")

    def _abort_flow(self, flow: _DownloadFlow, *, status_text: str, log_text: str) -> None:
        """Close an active download flow without auto-starting anything."""
        if self._flow is flow:
            self._flow = None
        self.view.close_download_dialog(flow.flow_id)

        reload_result = self.manager.reload(force=False)
        self._apply_reload_result(reload_result, log_events=False)
        if flow.origin == "A" and flow.previous_model_id is not None:
            if self.manager.snapshot.get_enabled_model(flow.previous_model_id) is not None:
                self.manager.select_model(flow.previous_model_id)
        self._refresh_models_view()
        self._set_state(UiState.IDLE)
        self.view.set_status(status_text)
        self._log(log_text, "WARNING")

    # ------------------------------------------------------------- processing events

    def _finish_processing_done(self, event: DoneEvent) -> None:
        message = event.message or "处理完成"
        result = event.result
        output_path = getattr(result, "output_path", None)
        if output_path is not None:
            self._last_output_path = Path(output_path)
            self.view.show_output_ready(self._last_output_path)
        self._job = None
        self._processing_cancel = None
        self.view.update_progress("done", 1, 1, message)
        self.view.set_status(message)
        self._log(message)
        self._set_state(UiState.IDLE)

    def _finish_processing_cancelled(self, event: CancelledEvent) -> None:
        self._job = None
        self._processing_cancel = None
        self.view.clear_progress()
        self.view.set_status("已取消处理")
        self._log("已取消处理", "WARNING")
        self._set_state(UiState.IDLE)

    def _finish_processing_error(self, event: ErrorEvent) -> None:
        self._job = None
        self._processing_cancel = None
        message = event.message or "处理失败"
        self.view.clear_progress()
        self.view.set_status("处理失败")
        self._log(f"处理失败：{message}", "ERROR")
        self._set_state(UiState.IDLE)
        self.view.show_error("处理失败", message)

    # ------------------------------------------------------------- view helpers

    def _refresh_models_view(self) -> None:
        snapshot = self.manager.snapshot
        options = self.manager.options
        selected = self.manager.selected_model_id
        self.view.show_models(options, selected)

        if selected is None:
            self.view.show_model_status(None, False, EMPTY_CATALOG_MESSAGE)
        else:
            option = next((o for o in options if o.id == selected), None)
            if option is None:
                self.view.show_model_status(None, False, EMPTY_CATALOG_MESSAGE)
            else:
                self.view.show_model_status(option.label, option.is_local, None)

        messages: list[str] = []
        state = self.manager.catalog_state
        if state.config_error:
            messages.append(f"模型配置错误：{state.config_error}")
        for issue in snapshot.errors:
            location = issue.location or "models"
            messages.append(f"模型配置错误：[{location}] {issue.message}")
        for issue in self.manager.warnings:
            location = issue.location or "models"
            prefix = "警告" if issue.level is IssueLevel.WARNING else "错误"
            messages.append(f"模型配置{prefix}：[{location}] {issue.message}")
        self.view.show_catalog_messages(tuple(messages), config_error=state.config_error)

    def _apply_reload_result(self, result: ReloadResult, *, log_events: bool) -> None:
        self._refresh_models_view()
        if not log_events:
            return
        if result.selection_message:
            self._log(result.selection_message, "WARNING" if result.selected_model_id else "INFO")
        if result.config_error:
            self._log(f"模型配置错误：{result.config_error}", "ERROR")
        if result.last_good_error:
            self._log(f"警告：{result.last_good_error}", "WARNING")
        if result.reloaded and result.errors:
            self._log(f"模型清单存在 {len(result.errors)} 个条目错误，详见错误提示", "WARNING")

    def _source_text(self, missing: tuple[ComponentSpec, ...]) -> str:
        present = [
            name
            for name in self._download_config.source_order
            if any(getattr(component, name) is not None for component in missing)
        ]
        if not present:
            return "未配置下载源"
        primary = _SOURCE_LABELS.get(present[0], present[0])
        if len(present) == 1:
            return primary
        fallbacks = "、".join(_SOURCE_LABELS.get(name, name) for name in present[1:])
        return f"{primary}（失败时自动尝试 {fallbacks}）"

    def _build_confirm_info(
        self, flow: _DownloadFlow, plan: InstallPlan | None
    ) -> DownloadConfirmInfo:
        plan_sizes: dict[str, int] = {}
        if plan is not None:
            for component_plan in plan.components:
                plan_sizes[component_plan.component.id] = component_plan.total_bytes
        component_infos = tuple(
            DownloadComponentInfo(
                component_id=component.id,
                version=component.version,
                size_bytes=plan_sizes.get(component.id),
            )
            for component in flow.missing
        )
        if plan is not None and all(info.size_bytes is not None for info in component_infos):
            total_bytes: int | None = sum(int(info.size_bytes or 0) for info in component_infos)
        else:
            total_bytes = None
        return DownloadConfirmInfo(
            flow_id=flow.flow_id,
            model_id=flow.model_id,
            model_name=flow.model_name,
            origin=flow.origin,
            missing_components=component_infos,
            total_bytes=total_bytes,
            destination=self.manager.models_root,
            source_text=self._source_text(flow.missing),
            note=NOTE_SELECTION if flow.origin == "A" else NOTE_START,
        )

    def _set_state(self, state: UiState) -> None:
        self.state = state
        self.view.show_state(state)

    def _log(self, text: str, level: str = "INFO") -> None:
        self.view.append_log(text, level)


__all__ = [
    "NOTE_SELECTION",
    "NOTE_START",
    "CONFIG_CHANGED_MESSAGE",
    "DownloadComponentInfo",
    "DownloadConfirmInfo",
    "AppView",
    "ProcessingWork",
    "AppController",
]
