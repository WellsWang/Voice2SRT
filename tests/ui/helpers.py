from __future__ import annotations

import queue
from pathlib import Path
from typing import Any

from voice2srt.config import DownloadConfig
from voice2srt.core.events import DownloadProgressEvent
from voice2srt.core.state import UiState
from voice2srt.models.fakes import FakeInstaller
from voice2srt.models.manager import ModelManager, ModelOption
from voice2srt.ui.controller import AppController, DownloadConfirmInfo, ProcessingWork
from tests.models.helpers import make_paths


class ManualRunner:
    """Deterministic BackgroundRunner: submitted jobs run only when the test calls run_all()."""

    def __init__(self) -> None:
        self.jobs: list[Any] = []
        self.shutdown_called = False
        self.shutdown_timeouts: list[float] = []

    def submit(self, work) -> None:
        self.jobs.append(work)

    def run_next(self) -> int:
        if not self.jobs:
            raise AssertionError("ManualRunner has no pending job")
        job = self.jobs.pop(0)
        job()
        return 1

    def run_all(self) -> int:
        count = 0
        while self.jobs:
            count += 1
            self.run_next()
        return count

    def shutdown(self, timeout: float = 2.0) -> None:
        self.shutdown_called = True
        self.shutdown_timeouts.append(timeout)


class FakeView:
    """Records every AppView call; never opens a real window."""

    def __init__(self) -> None:
        self.states: list[UiState] = []
        self.models: list[tuple[tuple[ModelOption, ...], str | None]] = []
        self.model_statuses: list[tuple[str | None, bool, str | None]] = []
        self.catalog_messages: list[tuple[tuple[str, ...], str | None]] = []
        self.statuses: list[str] = []
        self.logs: list[tuple[str, str]] = []
        self.progress: list[tuple[str, int, int, str]] = []
        self.progress_clear_count = 0
        self.opened_dialogs: list[tuple[int, str, str]] = []
        self.plan_infos: list[DownloadConfirmInfo] = []
        self.downloading: list[tuple[int, int | None]] = []
        self.download_progress: list[tuple[int, DownloadProgressEvent]] = []
        self.cancelling: list[tuple[int, str]] = []
        self.download_errors: list[tuple[int, str, int, int | None]] = []
        self.closed_dialogs: list[int] = []
        self.errors: list[tuple[str, str]] = []
        self.infos: list[tuple[str, str]] = []
        self.overwrite_calls: list[Path] = []
        self.overwrite_answer: Any = True
        self.output_ready: list[Path | None] = []
        self.actions: list[str] = []

    @property
    def state(self) -> UiState:
        return self.states[-1]

    @property
    def options(self) -> tuple[ModelOption, ...]:
        return self.models[-1][0]

    @property
    def selected_model_id(self) -> str | None:
        return self.models[-1][1]

    @property
    def labels(self) -> list[str]:
        return [option.label for option in self.options]

    def show_state(self, state: UiState) -> None:
        self.states.append(state)
        self.actions.append(f"state:{state.value}")

    def show_models(self, options: tuple[ModelOption, ...], selected_model_id: str | None) -> None:
        self.models.append((tuple(options), selected_model_id))

    def show_model_status(self, label: str | None, is_local: bool, message: str | None) -> None:
        self.model_statuses.append((label, is_local, message))

    def show_catalog_messages(self, messages: tuple[str, ...], *, config_error: str | None) -> None:
        self.catalog_messages.append((tuple(messages), config_error))

    def set_status(self, text: str) -> None:
        self.statuses.append(text)

    def append_log(self, text: str, level: str = "INFO") -> None:
        self.logs.append((text, level))

    def update_progress(self, stage: str, current: int, total: int, message: str) -> None:
        self.progress.append((stage, current, total, message))

    def clear_progress(self) -> None:
        self.progress_clear_count += 1

    def open_download_dialog(self, flow_id: int, model_name: str, origin: str) -> None:
        self.opened_dialogs.append((flow_id, model_name, origin))
        self.actions.append("open_download_dialog")

    def show_download_plan(self, info: DownloadConfirmInfo) -> None:
        self.plan_infos.append(info)

    def show_download_downloading(self, flow_id: int, total_bytes: int | None) -> None:
        self.downloading.append((flow_id, total_bytes))

    def update_download_progress(self, flow_id: int, event: DownloadProgressEvent) -> None:
        self.download_progress.append((flow_id, event))

    def show_download_cancelling(self, flow_id: int, message: str) -> None:
        self.cancelling.append((flow_id, message))

    def show_download_error(
        self, flow_id: int, message: str, downloaded_bytes: int, total_bytes: int | None
    ) -> None:
        self.download_errors.append((flow_id, message, downloaded_bytes, total_bytes))

    def close_download_dialog(self, flow_id: int) -> None:
        self.closed_dialogs.append(flow_id)

    def confirm_overwrite(self, path: Path) -> bool:
        self.overwrite_calls.append(path)
        self.actions.append("confirm_overwrite")
        if callable(self.overwrite_answer):
            return bool(self.overwrite_answer(path))
        return bool(self.overwrite_answer)

    def show_error(self, title: str, message: str) -> None:
        self.errors.append((title, message))

    def show_info(self, title: str, message: str) -> None:
        self.infos.append((title, message))

    def show_output_ready(self, path: Path | None) -> None:
        self.output_ready.append(path)

    # convenience accessors for assertions
    @property
    def last_messages(self) -> tuple[str, ...]:
        return self.catalog_messages[-1][0]

    @property
    def last_config_error(self) -> str | None:
        return self.catalog_messages[-1][1]

    def log_texts(self, level: str | None = None) -> list[str]:
        if level is None:
            return [text for text, _ in self.logs]
        return [text for text, lvl in self.logs if lvl == level]


def pump_events(controller: AppController, *, max_events: int = 10000) -> int:
    """Drain controller.event_queue on the current (test) thread."""
    count = 0
    while count < max_events:
        try:
            event = controller.event_queue.get_nowait()
        except queue.Empty:
            break
        count += 1
        controller.handle_event(event)
    return count


def run_jobs_and_pump(controller: AppController, runner: ManualRunner) -> int:
    ran = runner.run_all()
    pump_events(controller)
    return ran


def make_controller(
    tmp_path: Path,
    *,
    fake_kwargs: dict[str, Any] | None = None,
    processing_work: ProcessingWork | None = None,
    download_config: DownloadConfig | None = None,
):
    paths = make_paths(tmp_path)
    fake = FakeInstaller(models_root=paths.models_dir, **(fake_kwargs or {}))
    manager = ModelManager(paths, installer=fake)
    view = FakeView()
    runner = ManualRunner()
    controller = AppController(
        manager,
        view,
        runner=runner,
        download_config=download_config,
        processing_work=processing_work,
    )
    return paths, fake, manager, runner, view, controller
