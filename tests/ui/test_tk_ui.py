"""Widget-level Tk smoke tests (real Tk root, window withdrawn).

Skipped automatically when Tk/Tcl is not usable in the test environment.
They exercise the real ModelSelector / DownloadDialog / MainWindow wiring with
ManualRunner + FakeInstaller so no network, real models or modal message boxes
are involved.
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest

from voice2srt.config import DownloadConfig
from voice2srt.core.events import CancelledEvent, DoneEvent, StageEvent
from voice2srt.core.state import UiState
from voice2srt.models.fakes import FakeInstaller, write_fake_component
from voice2srt.models.manager import EMPTY_CATALOG_MESSAGE, ModelManager
from voice2srt.ui import main_window as main_window_module
from voice2srt.ui.main_window import MainWindow, open_output_location
from tests.models.helpers import DEFAULT_TEMPLATE_TEXT, make_paths, model_block
from tests.ui.helpers import ManualRunner

pytestmark = pytest.mark.unit

PLACEHOLDER_OUTPUT = "默认：与音频文件同目录"


def _cleanup(window: MainWindow) -> None:
    try:
        window._pump.stop()
    except Exception:  # noqa: BLE001
        pass
    try:
        window.controller.shutdown()  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        pass
    dialog = getattr(window, "_download_dialog", None)
    if dialog is not None:
        try:
            dialog.close()
        except Exception:  # noqa: BLE001
            pass
        window._download_dialog = None
    try:
        window.destroy()
    except tk.TclError:
        pass


def _make_window(tmp_path: Path, *, processing_work=None, fake_kwargs=None, with_local_06=False):
    paths = make_paths(tmp_path)
    fake = FakeInstaller(models_root=paths.models_dir, **(fake_kwargs or {}))
    manager = ModelManager(paths, installer=fake)
    if with_local_06:
        write_fake_component(manager.models_root, manager.snapshot.components["qwen3-asr-0.6b"])
        write_fake_component(manager.models_root, manager.snapshot.components["qwen3-forced-aligner-0.6b"])
        manager.refresh_local()
    runner = ManualRunner()
    # On Windows, Tcl/Tk library loading can transiently fail under pytest output
    # capture right after a previous root was destroyed; retry a few times before skipping.
    last_error: tk.TclError | None = None
    window: MainWindow | None = None
    for _attempt in range(5):
        runner = ManualRunner()
        try:
            window = MainWindow(
                manager,
                download_config=DownloadConfig(),
                runner=runner,
                processing_work=processing_work,
                pump_interval_ms=5,
            )
            break
        except tk.TclError as exc:  # pragma: no cover - display availability dependent
            last_error = exc
            time.sleep(0.1)
    if window is None:
        pytest.skip(f"Tk is not available: {last_error}")
    window.withdraw()
    window.update_idletasks()
    return window, paths, fake, manager, runner


@pytest.fixture
def app(tmp_path):
    window, paths, fake, manager, runner = _make_window(tmp_path)
    try:
        yield window, paths, fake, manager, runner
    finally:
        _cleanup(window)


def _is_disabled(widget) -> bool:
    return "disabled" in widget.state()


def _select_combo_index(window: MainWindow, index: int) -> None:
    combo = window.model_selector.combo
    combo.current(index)
    combo.event_generate("<<ComboboxSelected>>")
    window.update()


# ---------------------------------------------------------------------------
# initial layout
# ---------------------------------------------------------------------------


def test_initial_layout_labels_and_control_states(app):
    window, paths, fake, manager, runner = app

    assert window.title() == "Voice2SRT"
    combo = window.model_selector.combo
    assert tuple(combo.cget("values")) == ("Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B")
    assert str(combo.cget("state")) == "readonly"
    assert combo.current() == 0
    assert combo.get() == "Qwen3-ASR-1.7B"
    assert window.model_selector.status_var.get() == "尚未下载，选择后将提示下载"
    assert window.model_selector.message_frame.winfo_manager() == ""  # issue bar hidden

    assert str(window.audio_entry.cget("state")) == "readonly"
    assert window.audio_var.get() == ""
    assert str(window.output_dir_entry.cget("state")) == "readonly"
    assert window.output_dir_var.get() == PLACEHOLDER_OUTPUT
    assert window.keep_punctuation_var.get() is True

    assert window.status_var.get() == "就绪"
    assert float(window.progress_bar.cget("value")) == 0.0
    assert window.progress_percent_var.get() == ""
    assert window.log_text.get("1.0", "end-1c") == ""
    assert window._download_dialog is None

    # IDLE with models available: inputs enabled, start enabled, cancel/output disabled.
    assert not _is_disabled(window.choose_audio_button)
    assert not _is_disabled(window.choose_dir_button)
    assert not _is_disabled(window.reset_dir_button)
    assert not _is_disabled(window.keep_punctuation_check)
    assert not _is_disabled(window.model_selector.refresh_button)
    assert not _is_disabled(window.model_selector.open_config_button)
    assert not _is_disabled(window.start_button)
    assert _is_disabled(window.cancel_button)
    assert _is_disabled(window.open_output_button)


# ---------------------------------------------------------------------------
# config reload, local label, error bar, empty catalog
# ---------------------------------------------------------------------------


def test_local_label_dropdown_hot_reload_error_bar_and_empty_catalog(app):
    window, paths, fake, manager, runner = app

    # Make 0.6B locally ready outside the UI, then click refresh.
    write_fake_component(manager.models_root, manager.snapshot.components["qwen3-asr-0.6b"])
    write_fake_component(manager.models_root, manager.snapshot.components["qwen3-forced-aligner-0.6b"])
    window._on_refresh_models()
    window.update_idletasks()
    combo = window.model_selector.combo
    assert tuple(combo.cget("values")) == ("Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）")
    assert window.status_var.get() == "模型列表已刷新"

    # Choose the local model through the real combobox event.
    _select_combo_index(window, 1)
    assert manager.selected_model_id == "qwen3-asr-0.6b"
    assert combo.get() == "Qwen3-ASR-0.6B（本地）"
    assert window.model_selector.status_var.get() == "本地模型已就绪，可离线使用"
    assert window.status_var.get() == "本地模型已就绪，可离线使用"
    assert window._download_dialog is None  # local model never opens the download dialog

    # Hot-add a model by editing models.toml only; opening the dropdown reloads it.
    added = model_block(
        "qwen3-asr-0.6b-alt",
        "Qwen3-ASR-0.6B Alt",
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
        sort_order=5,
    )
    paths.models_config_path.write_text(DEFAULT_TEMPLATE_TEXT + "\n" + added, encoding="utf-8")
    window._on_model_before_dropdown()
    window.update_idletasks()
    assert tuple(combo.cget("values")) == (
        "Qwen3-ASR-0.6B Alt（本地）",  # reuses the already-local 0.6B + shared aligner
        "Qwen3-ASR-1.7B",
        "Qwen3-ASR-0.6B（本地）",
    )
    assert combo.get() == "Qwen3-ASR-0.6B（本地）"  # selection kept by model_id

    # Fatal config error: old list stays, error bar becomes visible and readable.
    bad = "schema_version = 1\nthis is not toml ["
    paths.models_config_path.write_text(bad, encoding="utf-8")
    window._on_model_before_dropdown()
    window.update_idletasks()
    selector = window.model_selector
    assert selector.message_frame.winfo_manager() == "grid"
    assert "模型配置有误" in selector.message_var.get()
    assert tuple(combo.cget("values")) == (
        "Qwen3-ASR-0.6B Alt（本地）",
        "Qwen3-ASR-1.7B",
        "Qwen3-ASR-0.6B（本地）",
    )
    assert "[错误]" in window.log_text.get("1.0", "end")
    assert not _is_disabled(window.start_button)  # fallback list still usable

    # Empty enabled catalog: dropdown empty, start disabled, status explains why.
    components_only = DEFAULT_TEMPLATE_TEXT.split("[[models]]")[0]
    paths.models_config_path.write_text(components_only, encoding="utf-8")
    window._on_refresh_models()
    window.update_idletasks()
    assert tuple(combo.cget("values")) == ()
    assert combo.get() == ""
    assert selector.message_frame.winfo_manager() == ""  # issue bar cleared
    assert _is_disabled(window.start_button)
    assert _is_disabled(window.cancel_button)
    assert window.status_var.get() == EMPTY_CATALOG_MESSAGE
    assert selector.status_var.get() == EMPTY_CATALOG_MESSAGE

    # Restore default config: controls and labels recover.
    paths.models_config_path.write_text(DEFAULT_TEMPLATE_TEXT, encoding="utf-8")
    window._on_refresh_models()
    window.update_idletasks()
    assert tuple(combo.cget("values")) == ("Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）")
    assert not _is_disabled(window.start_button)
    assert window.status_var.get() == "模型列表已刷新"


# ---------------------------------------------------------------------------
# download dialog: select non-local -> confirm -> progress -> local label; cancel path
# ---------------------------------------------------------------------------


def test_download_dialog_flow_confirm_progress_success_and_cancel(app):
    window, paths, fake, manager, runner = app
    combo = window.model_selector.combo

    # Select the non-local 0.6B model: dialog opens in preparing phase, controls lock.
    _select_combo_index(window, 1)
    dialog = window._download_dialog
    assert dialog is not None
    assert dialog.phase == "preparing"
    assert dialog.heading_var.get().startswith("正在获取 Qwen3-ASR-0.6B 的下载信息")
    assert dialog.cancel_button.winfo_manager() == "grid"
    assert dialog.confirm_button.winfo_manager() == ""
    assert window.controller.state is UiState.DOWNLOADING
    assert _is_disabled(window.start_button)
    assert _is_disabled(window.cancel_button)  # main cancel disabled; dialog owns cancel
    assert _is_disabled(window.choose_audio_button)
    assert _is_disabled(window.choose_dir_button)
    assert _is_disabled(window.keep_punctuation_check)
    assert str(combo.cget("state")) == "disabled"
    assert _is_disabled(window.model_selector.refresh_button)
    assert len(runner.jobs) == 1  # metadata planning job pending

    # Run metadata plan and pump into the dialog → confirmation phase.
    runner.run_all()
    assert window._pump.poll_now() >= 1
    window.update_idletasks()
    assert dialog.phase == "confirm"
    assert dialog.heading_var.get() == "需要下载模型"
    details = dialog.details_text.get("1.0", "end-1c")
    assert "模型：Qwen3-ASR-0.6B" in details
    assert "qwen3-asr-0.6b（version 2026-12-22-m0，100 B）" in details
    assert "qwen3-forced-aligner-0.6b（version 2026-12-22-m0，100 B）" in details
    assert "下载大小：约 200 B" in details
    assert "下载源：ModelScope（失败时自动尝试 Hugging Face）" in details
    assert "现在不会开始转写" in details
    assert dialog.confirm_button.winfo_manager() == "grid"
    assert not _is_disabled(dialog.confirm_button)
    assert window.controller.download_phase == "confirming"

    # Confirm via the real dialog button.
    dialog.confirm_button.invoke()
    window.update_idletasks()
    assert window.controller.download_phase == "downloading"
    assert dialog.phase == "downloading"
    assert len(runner.jobs) == 1

    # Run the download worker and pump progress/success.
    runner.run_all()
    assert window._pump.poll_now() >= 1
    window.update_idletasks()
    assert window._download_dialog is None  # dialog closed by controller after success
    assert window.controller.state is UiState.IDLE
    assert str(combo.cget("state")) == "readonly"
    assert tuple(combo.cget("values")) == ("Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）")
    assert combo.get() == "Qwen3-ASR-0.6B（本地）"
    assert window.model_selector.status_var.get() == "本地模型已就绪，可离线使用"
    assert window.status_var.get() == "模型已就绪，可离线使用"
    assert not _is_disabled(window.start_button)
    assert not _is_disabled(window.choose_audio_button)
    assert "下载完成，已就绪（本地）" in window.log_text.get("1.0", "end")

    # Now choose the still-missing 1.7B model and cancel inside the confirmation dialog.
    _select_combo_index(window, 0)
    dialog2 = window._download_dialog
    assert dialog2 is not None and dialog2.phase == "preparing"
    assert combo.get() == "Qwen3-ASR-1.7B"
    runner.run_all()
    window._pump.poll_now()
    window.update_idletasks()
    assert dialog2.phase == "confirm"
    dialog2.cancel_button.invoke()
    window.update_idletasks()
    assert window._download_dialog is None
    assert window.controller.state is UiState.IDLE
    assert str(combo.cget("state")) == "readonly"
    assert combo.get() == "Qwen3-ASR-0.6B（本地）"  # reverted to previous selection
    assert manager.selected_model_id == "qwen3-asr-0.6b"
    assert "已取消模型下载" in window.log_text.get("1.0", "end")
    assert not _is_disabled(window.start_button)
    assert fake.calls and all([c.id for c in call] == ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"] for call in fake.calls)


# ---------------------------------------------------------------------------
# processing placeholder: control states + cancel button
# ---------------------------------------------------------------------------


def test_processing_control_states_and_cancel_button(tmp_path):
    started = []

    def processing_work(job, emit, cancel):
        started.append(job)
        emit(StageEvent(stage="asr", message="处理中", step=1, total_steps=2))
        if cancel.is_set():
            emit(CancelledEvent(stage="asr"))
            return
        emit(DoneEvent(message="不应完成"))

    window, paths, fake, manager, runner = _make_window(
        tmp_path, processing_work=processing_work, with_local_06=True
    )
    try:
        combo = window.model_selector.combo
        assert tuple(combo.cget("values")) == ("Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B（本地）")
        _select_combo_index(window, 1)
        assert manager.selected_model_id == "qwen3-asr-0.6b"
        assert window._download_dialog is None

        audio = tmp_path / "audio.mp3"
        audio.write_bytes(b"fake audio")
        window._audio_path = audio
        window.audio_var.set(str(audio))

        window.start_button.invoke()  # click 开始生成
        window.update_idletasks()
        assert window.controller.state is UiState.PROCESSING
        assert _is_disabled(window.start_button)
        assert _is_disabled(window.choose_audio_button)
        assert _is_disabled(window.choose_dir_button)
        assert _is_disabled(window.keep_punctuation_check)
        assert str(combo.cget("state")) == "disabled"
        assert _is_disabled(window.model_selector.refresh_button)
        assert not _is_disabled(window.cancel_button)
        assert float(window.progress_bar.cget("value")) == 0.0
        assert len(runner.jobs) == 1
        assert started == []

        window.cancel_button.invoke()  # request cancellation
        window.update_idletasks()
        assert window.status_var.get() == "正在取消处理…"
        runner.run_all()
        window._pump.poll_now()
        window.update_idletasks()

        assert window.controller.state is UiState.IDLE
        assert len(started) == 1 and started[0].audio_path == audio
        assert _is_disabled(window.cancel_button)
        assert not _is_disabled(window.start_button)
        assert not _is_disabled(window.choose_audio_button)
        assert str(combo.cget("state")) == "readonly"
        assert window.status_var.get() == "已取消处理"
        assert float(window.progress_bar.cget("value")) == 0.0
        assert window.progress_percent_var.get() == ""
        assert "已取消处理" in window.log_text.get("1.0", "end")
    finally:
        _cleanup(window)


# ---------------------------------------------------------------------------
# M7: output-ready button and opening the output location
# ---------------------------------------------------------------------------


def test_open_output_button_enables_after_success_and_opens_output(tmp_path, monkeypatch):
    target = tmp_path / "audio.srt"
    result = SimpleNamespace(output_path=target, cue_count=2)

    def processing_work(job, emit, cancel):
        target.write_text("1\n", encoding="utf-8")
        emit(StageEvent(stage="write", message="正在写出字幕文件"))
        emit(DoneEvent(result=result, message="生成完成：audio.srt（2 条字幕）"))

    window, paths, fake, manager, runner = _make_window(
        tmp_path, processing_work=processing_work, with_local_06=True
    )
    try:
        _select_combo_index(window, 1)
        audio = tmp_path / "audio.mp3"
        audio.write_bytes(b"fake audio")
        window._audio_path = audio
        window.audio_var.set(str(audio))
        assert _is_disabled(window.open_output_button)  # nothing generated yet

        window.start_button.invoke()
        window.update_idletasks()
        assert window.controller.state is UiState.PROCESSING
        assert _is_disabled(window.open_output_button)

        runner.run_all()
        window._pump.poll_now()
        window.update_idletasks()
        assert window.controller.state is UiState.IDLE
        assert window.controller.last_output_path == target
        assert not _is_disabled(window.open_output_button)
        assert window.status_var.get() == "生成完成：audio.srt（2 条字幕）"
        assert not _is_disabled(window.start_button)
        assert _is_disabled(window.cancel_button)

        opened: list[Path] = []
        monkeypatch.setattr(
            main_window_module, "open_output_location", lambda path: opened.append(Path(path))
        )
        window.open_output_button.invoke()
        window.update_idletasks()
        assert opened == [target]
        assert window.controller.state is UiState.IDLE  # opening output does not change state
    finally:
        _cleanup(window)


def test_open_output_location_uses_explorer_select_and_fallback(tmp_path, monkeypatch):
    if main_window_module.os.name != "nt":
        pytest.skip("Windows Explorer behavior test")
    target = tmp_path / "audio.srt"
    target.write_text("1\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_popen(args, **kwargs):
        calls.append(list(args))
        return SimpleNamespace()

    monkeypatch.setattr(main_window_module.subprocess, "Popen", fake_popen)
    open_output_location(target)
    assert calls[-1] == ["explorer", "/select,", str(target)]

    directory = tmp_path / "out"
    directory.mkdir()
    open_output_location(directory)
    assert calls[-1] == ["explorer", str(directory)]

    with pytest.raises(FileNotFoundError):
        open_output_location(tmp_path / "missing" / "nested" / "x.srt")

    # If launching Explorer fails, fall back to os.startfile on the parent directory.
    def failing_popen(args, **kwargs):
        raise OSError("no explorer")

    started: list[str] = []
    monkeypatch.setattr(main_window_module.subprocess, "Popen", failing_popen)
    monkeypatch.setattr(
        main_window_module.os,
        "startfile",
        lambda path: started.append(str(path)),
        raising=False,
    )
    open_output_location(target)
    assert started == [str(target.parent)]
