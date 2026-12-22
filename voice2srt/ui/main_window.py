"""Tkinter main window for Voice2SRT (M3: model selection/download + placeholder task).

The window implements the AppView protocol and delegates all decisions to
AppController. All model/worker events are processed on the Tk main thread via
QueuePump; background threads never touch widgets.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from voice2srt.config import AppConfig, DownloadConfig
from voice2srt.core.events import DownloadProgressEvent
from voice2srt.core.state import UiState
from voice2srt.models.manager import ModelManager, ModelOption
from voice2srt.ui.controller import (
    AppController,
    DownloadConfirmInfo,
    ProcessingWork,
)
from voice2srt.ui.download_dialog import DownloadDialog
from voice2srt.ui.model_selector import ModelSelector
from voice2srt.ui.queue_pump import QueuePump
from voice2srt.ui.runner import BackgroundRunner

_STATUS_PREFIX = {"WARNING": "[警告] ", "ERROR": "[错误] ", "CRITICAL": "[错误] ", "DEBUG": "[调试] "}
_PLACEHOLDER_OUTPUT = "默认：与音频文件同目录"


def open_output_location(path: Path) -> None:
    """Reveal a generated SRT in Explorer (or open its directory); no shell."""
    target = Path(path)
    if not target.exists() and not target.parent.exists():
        raise FileNotFoundError(f"输出位置不存在：{target}")
    if os.name == "nt":
        try:
            if target.is_file():
                subprocess.Popen(["explorer", "/select,", str(target)])  # noqa: S603
            else:
                subprocess.Popen(["explorer", str(target)])  # noqa: S603
            return
        except OSError:
            if target.is_file():
                os.startfile(str(target.parent))  # type: ignore[attr-defined]
            else:
                os.startfile(str(target))  # type: ignore[attr-defined]
            return
    if sys.platform == "darwin":
        args = ["open", "-R", str(target)] if target.is_file() else ["open", str(target)]
        subprocess.Popen(args)  # noqa: S603
        return
    directory = target.parent if target.is_file() else target
    webbrowser.open(directory.as_uri())


class MainWindow(tk.Tk):
    """Tk root window implementing :class:`AppView`."""

    def __init__(
        self,
        manager: ModelManager,
        *,
        download_config: DownloadConfig | None = None,
        keep_punctuation_default: bool = True,
        runner: BackgroundRunner | None = None,
        processing_work: ProcessingWork | None = None,
        pump_interval_ms: int = 50,
        config: AppConfig | None = None,
    ) -> None:
        super().__init__()
        self.manager = manager
        self.title("Voice2SRT")
        self.geometry("880x680")
        self.minsize(780, 600)

        self._model_options: tuple[ModelOption, ...] = ()
        self._state = UiState.IDLE
        self._has_models = False
        self._audio_path: Path | None = None
        self._output_dir: Path | None = None
        self._last_output_path: Path | None = None
        self._download_dialog: DownloadDialog | None = None
        self._closing = False
        self.controller: AppController | None = None

        self._setup_style()
        self._build_widgets(keep_punctuation_default)

        self.controller = AppController(
            manager,
            self,
            runner=runner,
            download_config=download_config,
            processing_work=processing_work,
            config=config,
        )
        self._pump = QueuePump(
            self,
            self.controller.event_queue,
            self.controller.handle_event,
            interval_ms=pump_interval_ms,
        )
        self._pump.start()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------- style/layout

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        for theme in ("vista", "clam"):
            try:
                style.theme_use(theme)
                break
            except tk.TclError:
                continue
        try:
            base_font = ("Microsoft YaHei UI", 10)
            style.configure(".", font=base_font)
            style.configure("Title.TLabel", font=("Microsoft YaHei UI", 15, "bold"))
            style.configure("Hint.TLabel", foreground="#555555")
            style.configure("Status.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
            style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))
        except tk.TclError:
            pass
        self.option_add("*Font", ("Microsoft YaHei UI", 10))

    def _build_widgets(self, keep_punctuation_default: bool) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        main = ttk.Frame(self, padding=16)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)

        # Title.
        ttk.Label(main, text="Voice2SRT · 本地语音生成字幕", style="Title.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
        )

        # Audio file.
        row = 1
        ttk.Label(main, text="音频文件").grid(row=row, column=0, sticky="w", padx=(0, 8), pady=(0, 8))
        self.audio_var = tk.StringVar(value="")
        self.audio_entry = ttk.Entry(main, textvariable=self.audio_var, state="readonly")
        self.audio_entry.grid(row=row, column=1, sticky="ew", pady=(0, 8))
        self.choose_audio_button = ttk.Button(
            main, text="选择音频…", command=self._choose_audio, width=12
        )
        self.choose_audio_button.grid(row=row, column=2, sticky="e", padx=(8, 0), pady=(0, 8))

        # Output directory.
        row = 2
        ttk.Label(main, text="输出目录").grid(row=row, column=0, sticky="w", padx=(0, 8), pady=(0, 8))
        self.output_dir_var = tk.StringVar(value=_PLACEHOLDER_OUTPUT)
        self.output_dir_entry = ttk.Entry(main, textvariable=self.output_dir_var, state="readonly")
        self.output_dir_entry.grid(row=row, column=1, sticky="ew", pady=(0, 8))
        output_buttons = ttk.Frame(main)
        output_buttons.grid(row=row, column=2, sticky="e", padx=(8, 0), pady=(0, 8))
        self.choose_dir_button = ttk.Button(
            output_buttons, text="选择目录…", command=self._choose_output_dir, width=11
        )
        self.choose_dir_button.grid(row=0, column=0)
        self.reset_dir_button = ttk.Button(
            output_buttons, text="恢复默认", command=self._reset_output_dir, width=9
        )
        self.reset_dir_button.grid(row=0, column=1, padx=(6, 0))

        # Model selector (label + combobox + status + config issue bar).
        self.model_selector = ModelSelector(
            main,
            on_model_chosen=self._on_model_chosen,
            on_before_dropdown=self._on_model_before_dropdown,
            on_refresh=self._on_refresh_models,
            on_open_config=self._on_open_model_config,
        )
        self.model_selector.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 10))

        # Punctuation option.
        self.keep_punctuation_var = tk.BooleanVar(value=bool(keep_punctuation_default))
        self.keep_punctuation_check = ttk.Checkbutton(
            main,
            text="保留逗号、句号（，。,.）",
            variable=self.keep_punctuation_var,
            command=self._on_punctuation_changed,
        )
        self.keep_punctuation_check.grid(row=4, column=1, sticky="w", pady=(0, 2))
        ttk.Label(
            main,
            text="关闭后仍保留问号、感叹号、引号；3.14、1,000 等数字内符号不受影响。",
            style="Hint.TLabel",
        ).grid(row=5, column=1, columnspan=2, sticky="w", pady=(0, 10))

        # Action buttons.
        actions = ttk.Frame(main)
        actions.grid(row=6, column=0, columnspan=3, sticky="w", pady=(0, 10))
        self.start_button = ttk.Button(
            actions, text="开始生成", command=self._on_start, width=14, style="Accent.TButton"
        )
        self.start_button.grid(row=0, column=0)
        self.cancel_button = ttk.Button(actions, text="取消", command=self._on_cancel, width=10)
        self.cancel_button.grid(row=0, column=1, padx=(8, 0))
        self.open_output_button = ttk.Button(
            actions, text="打开输出目录", command=self._on_open_output, width=14
        )
        self.open_output_button.grid(row=0, column=2, padx=(8, 0))

        # Progress.
        progress_frame = ttk.Frame(main)
        progress_frame.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        progress_frame.columnconfigure(0, weight=1)
        self.progress_bar = ttk.Progressbar(
            progress_frame, mode="determinate", maximum=100.0, value=0.0
        )
        self.progress_bar.grid(row=0, column=0, sticky="ew")
        self.progress_percent_var = tk.StringVar(value="")
        self.progress_percent_label = ttk.Label(
            progress_frame, textvariable=self.progress_percent_var, width=6, anchor="e"
        )
        self.progress_percent_label.grid(row=0, column=1, padx=(8, 0))

        # Status line.
        self.status_var = tk.StringVar(value="就绪")
        self.status_label = ttk.Label(
            main, textvariable=self.status_var, style="Status.TLabel", wraplength=820, justify="left"
        )
        self.status_label.grid(row=8, column=0, columnspan=3, sticky="w", pady=(0, 10))

        # Log.
        ttk.Label(main, text="日志").grid(row=9, column=0, sticky="nw", padx=(0, 8))
        log_frame = ttk.Frame(main)
        log_frame.grid(row=9, column=1, columnspan=2, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        main.rowconfigure(9, weight=1)
        self.log_text = tk.Text(
            log_frame,
            height=10,
            wrap="word",
            state="disabled",
            font=("Microsoft YaHei UI", 9),
            background="#f8fafc",
            relief="solid",
            borderwidth=1,
        )
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.tag_configure("warning", foreground="#b45309")
        self.log_text.tag_configure("error", foreground="#b91c1c")
        self.log_text.tag_configure("info", foreground="#111827")

    # ------------------------------------------------------------- user input helpers

    def _choose_audio(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="选择音频文件",
            filetypes=[("音频文件 (MP3/WAV)", "*.mp3 *.wav"), ("MP3", "*.mp3"), ("WAV", "*.wav")],
        )
        if not path:
            return
        self._audio_path = Path(path)
        self.audio_var.set(str(self._audio_path))
        self.append_log(f"已选择音频：{self._audio_path}")
        self.set_status("请点击“开始生成”")

    def _choose_output_dir(self) -> None:
        initial = str(self._output_dir or (self._audio_path.parent if self._audio_path else Path.home()))
        path = filedialog.askdirectory(parent=self, title="选择输出目录", initialdir=initial, mustexist=False)
        if not path:
            return
        self._output_dir = Path(path)
        self.output_dir_var.set(str(self._output_dir))
        self.append_log(f"输出目录：{self._output_dir}")

    def _reset_output_dir(self) -> None:
        self._output_dir = None
        self.output_dir_var.set(_PLACEHOLDER_OUTPUT)
        self.append_log("输出目录恢复默认：与音频文件同目录")

    def _on_model_before_dropdown(self) -> None:
        if self.controller is not None:
            self.controller.reload_before_dropdown()

    def _on_model_chosen(self, model_id: str) -> None:
        if self.controller is not None:
            self.controller.select_model_requested(model_id)

    def _on_refresh_models(self) -> None:
        if self.controller is not None:
            self.controller.refresh_models_requested()

    def _on_open_model_config(self) -> None:
        path = self.manager.paths.models_config_path
        if not path.is_file() and self.controller is not None:
            self.controller.refresh_models_requested()  # CatalogStore reseeds a missing file
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                webbrowser.open(path.as_uri())
        except OSError as exc:
            self.show_error("无法打开模型配置", f"无法打开 {path}：\n{exc}")
            return
        self.append_log(f"已打开模型配置：{path}（保存后点开下拉或点击“刷新模型列表”即可生效）")

    def _on_punctuation_changed(self) -> None:
        self.set_status("将保留标点" if self.keep_punctuation_var.get() else "将不保留逗号和句号")

    def _on_start(self) -> None:
        if self.controller is None:
            return
        self.controller.request_start(
            self._audio_path,
            self._output_dir,
            bool(self.keep_punctuation_var.get()),
        )

    def _on_cancel(self) -> None:
        if self.controller is not None:
            self.controller.cancel_current()

    def _on_open_output(self) -> None:
        path = self._last_output_path
        if path is None:
            return
        try:
            open_output_location(path)
        except Exception as exc:  # noqa: BLE001 - user-visible error only
            self.show_error("无法打开输出目录", f"无法打开输出位置：\n{path}\n\n{exc}")

    # ------------------------------------------------------------- AppView protocol

    def show_state(self, state: UiState) -> None:
        self._state = state
        self._update_controls()

    def show_models(self, options: tuple[ModelOption, ...], selected_model_id: str | None) -> None:
        self._model_options = tuple(options)
        self._has_models = bool(self._model_options)
        self.model_selector.set_options(self._model_options, selected_model_id)
        self._update_controls()

    def show_model_status(self, label: str | None, is_local: bool, message: str | None) -> None:
        self.model_selector.set_model_status(label, is_local, message)

    def show_catalog_messages(self, messages: tuple[str, ...], *, config_error: str | None) -> None:
        self.model_selector.set_messages(messages, config_error=config_error)

    def set_status(self, text: str) -> None:
        self.status_var.set(text)

    def append_log(self, text: str, level: str = "INFO") -> None:
        stamp = time.strftime("%H:%M:%S")
        prefix = _STATUS_PREFIX.get(level.upper(), "")
        tag = "error" if level.upper() in ("ERROR", "CRITICAL") else "warning" if level.upper() == "WARNING" else "info"
        line = f"[{stamp}] {prefix}{text}\n"
        try:
            self.log_text.configure(state="normal")
            self.log_text.insert("end", line, tag)
            self.log_text.see("end")
            self.log_text.configure(state="disabled")
        except tk.TclError:
            pass

    def update_progress(self, stage: str, current: int, total: int, message: str) -> None:
        percent = 100.0 * current / total if total > 0 else 0.0
        percent = max(0.0, min(100.0, percent))
        self.progress_bar.configure(value=percent)
        self.progress_percent_var.set(f"{percent:.0f}%")

    def clear_progress(self) -> None:
        self.progress_bar.configure(value=0.0)
        self.progress_percent_var.set("")

    def open_download_dialog(self, flow_id: int, model_name: str, origin: str) -> None:
        if self._download_dialog is not None:
            self._download_dialog.close()
        self._download_dialog = DownloadDialog(
            self,
            flow_id=flow_id,
            model_name=model_name,
            origin=origin,
            on_confirm=self._download_confirm,
            on_cancel=self._download_cancel,
            on_retry=self._download_retry,
        )
        self._update_controls()

    def _download_confirm(self, flow_id: int) -> None:
        if self.controller is not None:
            self.controller.confirm_download(flow_id)

    def _download_cancel(self, flow_id: int) -> None:
        if self.controller is not None:
            self.controller.cancel_download(flow_id)

    def _download_retry(self, flow_id: int) -> None:
        if self.controller is not None:
            self.controller.retry_download(flow_id)

    def show_download_plan(self, info: DownloadConfirmInfo) -> None:
        dialog = self._download_dialog
        if dialog is not None and dialog.flow_id == info.flow_id:
            dialog.set_plan(info)

    def show_download_downloading(self, flow_id: int, total_bytes: int | None) -> None:
        dialog = self._download_dialog
        if dialog is not None and dialog.flow_id == flow_id:
            dialog.show_downloading(total_bytes)

    def update_download_progress(self, flow_id: int, event: DownloadProgressEvent) -> None:
        dialog = self._download_dialog
        if dialog is not None and dialog.flow_id == flow_id:
            dialog.update_progress(event)

    def show_download_cancelling(self, flow_id: int, message: str) -> None:
        dialog = self._download_dialog
        if dialog is not None and dialog.flow_id == flow_id:
            dialog.set_cancelling(message)

    def show_download_error(
        self, flow_id: int, message: str, downloaded_bytes: int, total_bytes: int | None
    ) -> None:
        dialog = self._download_dialog
        if dialog is not None and dialog.flow_id == flow_id:
            dialog.set_error(message, downloaded_bytes, total_bytes)

    def close_download_dialog(self, flow_id: int) -> None:
        dialog = self._download_dialog
        if dialog is not None and dialog.flow_id == flow_id:
            self._download_dialog = None
            dialog.close()
        if self.controller is not None:
            self._update_controls()

    def confirm_overwrite(self, path: Path) -> bool:
        return bool(
            messagebox.askokcancel(
                "覆盖确认",
                f"目标文件已存在：\n{path}\n\n是否覆盖？",
                parent=self,
            )
        )

    def show_error(self, title: str, message: str) -> None:
        messagebox.showerror(title, message, parent=self)

    def show_info(self, title: str, message: str) -> None:
        messagebox.showinfo(title, message, parent=self)

    def show_output_ready(self, path: Path | None) -> None:
        self._last_output_path = Path(path) if path is not None else None
        self._update_controls()

    # ------------------------------------------------------------- control state

    def _set_enabled(self, widget: tk.Misc, enabled: bool) -> None:
        try:
            if enabled:
                widget.state(["!disabled"])  # type: ignore[attr-defined]
            else:
                widget.state(["disabled"])  # type: ignore[attr-defined]
        except (AttributeError, tk.TclError):
            pass

    def _update_controls(self) -> None:
        if self._closing:
            return
        idle = self._state is UiState.IDLE
        self._set_enabled(self.choose_audio_button, idle)
        self._set_enabled(self.choose_dir_button, idle)
        self._set_enabled(self.reset_dir_button, idle)
        self._set_enabled(self.keep_punctuation_check, idle)
        self.model_selector.set_enabled(idle)
        self._set_enabled(self.start_button, idle and self._has_models)
        self._set_enabled(self.cancel_button, self._state is UiState.PROCESSING)
        self._set_enabled(
            self.open_output_button, idle and self._last_output_path is not None
        )

    # ------------------------------------------------------------- close

    def _on_close(self) -> None:
        controller = self.controller
        if controller is not None and controller.state is not UiState.IDLE and not self._closing:
            if not messagebox.askokcancel(
                "退出确认",
                "当前有任务正在进行，确定要取消并退出吗？",
                parent=self,
            ):
                return
        self._closing = True
        try:
            self._pump.stop()
        except Exception:  # noqa: BLE001
            pass
        if controller is not None:
            controller.shutdown()
        if self._download_dialog is not None:
            dialog = self._download_dialog
            self._download_dialog = None
            dialog.close()
        try:
            self.destroy()
        except tk.TclError:
            pass


__all__ = ["MainWindow", "open_output_location"]
