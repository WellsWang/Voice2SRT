"""Modal-style download dialog (preparing → confirm → progress → error/retry).

The dialog never blocks the Tk event loop with ``wait_window``; it is a
Toplevel with ``grab_set`` whose buttons call back into AppController. The
controller updates it through the AppView methods.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from voice2srt.core.events import DownloadProgressEvent
from voice2srt.ui.controller import DownloadConfirmInfo

_CONFIRM_PHASE = "confirm"
_PREPARING_PHASE = "preparing"
_DOWNLOADING_PHASE = "downloading"
_CANCELLING_PHASE = "cancelling"
_ERROR_PHASE = "error"
_CLOSED_PHASE = "closed"


def format_bytes(value: int | None) -> str:
    """Human-readable binary size; None/unknown becomes '大小未知'."""
    if value is None:
        return "大小未知"
    if value < 1024:
        return f"{int(value)} B"
    size = float(value)
    for unit in ("KB", "MB", "GB", "TB"):
        size /= 1024.0
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
    return f"{size:.1f} TB"


def format_eta(seconds: float | None) -> str:
    """Format a duration in seconds as Chinese ETA text (empty when unknown)."""
    if seconds is None or seconds < 0 or seconds == float("inf"):
        return ""
    total = int(round(seconds))
    if total >= 3600:
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours} 小时 {minutes} 分 {secs} 秒"
    if total >= 60:
        minutes, secs = divmod(total, 60)
        return f"{minutes} 分 {secs:02d} 秒"
    return f"{total} 秒"


def format_speed(bytes_per_second: float | None) -> str:
    if bytes_per_second is None or bytes_per_second <= 0:
        return ""
    return f"{format_bytes(int(bytes_per_second))}/s"


def format_progress_bytes(event: DownloadProgressEvent) -> str:
    """The '已下载 ... · speed · ETA' line for a progress event."""
    if event.overall_bytes_total is not None:
        text = (
            f"已下载 {format_bytes(event.overall_bytes_downloaded)} / "
            f"{format_bytes(event.overall_bytes_total)}"
        )
    else:
        text = f"已下载 {format_bytes(event.overall_bytes_downloaded)}"
    speed = format_speed(event.speed_bps)
    if speed:
        text += f" · {speed}"
    if (
        event.speed_bps
        and event.speed_bps > 0
        and event.overall_bytes_total is not None
        and event.overall_bytes_downloaded <= event.overall_bytes_total
    ):
        remaining = event.overall_bytes_total - event.overall_bytes_downloaded
        eta = format_eta(remaining / event.speed_bps)
        if eta:
            text += f" · 预计剩余 {eta}"
    return text


class DownloadDialog(tk.Toplevel):
    """One dialog instance per download flow; all state changes happen on Tk main thread."""

    def __init__(
        self,
        parent: tk.Misc,
        *,
        flow_id: int,
        model_name: str,
        origin: str,
        on_confirm: Callable[[int], object],
        on_cancel: Callable[[int], object],
        on_retry: Callable[[int], object],
    ) -> None:
        super().__init__(parent)
        self.flow_id = flow_id
        self.model_name = model_name
        self.origin = origin
        self._on_confirm = on_confirm
        self._on_cancel = on_cancel
        self._on_retry = on_retry

        self.phase = _PREPARING_PHASE
        self.confirm_info: DownloadConfirmInfo | None = None
        self.last_event: DownloadProgressEvent | None = None
        self.error_message: str | None = None
        self._total_bytes: int | None = None
        self._bar_running = False
        self._closed = False

        self.title("下载模型")
        self.resizable(False, False)
        try:
            self.transient(parent)
        except tk.TclError:
            pass
        self.protocol("WM_DELETE_WINDOW", self._on_close_requested)

        outer = ttk.Frame(self, padding=16)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.columnconfigure(0, weight=1)

        self.heading_var = tk.StringVar(value=f"正在获取 {model_name} 的下载信息…")
        self.heading_label = ttk.Label(
            outer,
            textvariable=self.heading_var,
            font=("Microsoft YaHei UI", 11, "bold"),
            wraplength=540,
            justify="left",
        )
        self.heading_label.grid(row=0, column=0, sticky="w", pady=(0, 10))

        # Confirmation / error text area.
        self.details_text = tk.Text(
            outer,
            height=10,
            width=64,
            wrap="word",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10),
            state="disabled",
        )
        self.details_text.grid(row=1, column=0, sticky="ew")

        # Progress area (hidden during confirm/error).
        self.progress_frame = ttk.Frame(outer)
        self.progress_frame.grid(row=1, column=0, sticky="ew")
        self.progress_frame.columnconfigure(0, weight=1)

        self.component_var = tk.StringVar(value="")
        self.component_label = ttk.Label(self.progress_frame, textvariable=self.component_var, wraplength=540)
        self.component_label.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.progress_bar = ttk.Progressbar(
            self.progress_frame, mode="indeterminate", maximum=100.0, length=540
        )
        self.progress_bar.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        self.bytes_var = tk.StringVar(value="")
        self.bytes_label = ttk.Label(self.progress_frame, textvariable=self.bytes_var, wraplength=540)
        self.bytes_label.grid(row=2, column=0, sticky="w")

        self.progress_message_var = tk.StringVar(value="")
        self.progress_message_label = ttk.Label(
            self.progress_frame, textvariable=self.progress_message_var, wraplength=540, foreground="#555555"
        )
        self.progress_message_label.grid(row=3, column=0, sticky="w", pady=(4, 0))

        # Buttons.
        self.button_frame = ttk.Frame(outer)
        self.button_frame.grid(row=2, column=0, sticky="e", pady=(14, 0))
        self.cancel_button = ttk.Button(
            self.button_frame, text="取消", command=self._cancel_clicked, width=10
        )
        self.confirm_button = ttk.Button(
            self.button_frame, text="下载", command=self._confirm_clicked, width=10
        )
        self.retry_button = ttk.Button(
            self.button_frame, text="重试", command=self._retry_clicked, width=10
        )
        self.cancel_button.grid(row=0, column=0, padx=(0, 8))
        self.confirm_button.grid(row=0, column=1)
        self.retry_button.grid(row=0, column=1)

        self._show_preparing()
        try:
            self.grab_set()
        except tk.TclError:
            pass

    # ------------------------------------------------------------- phases

    def _show_preparing(self) -> None:
        self.phase = _PREPARING_PHASE
        self.title("下载模型")
        self.heading_var.set(f"正在获取 {self.model_name} 的下载信息…")
        self.details_text.grid_remove()
        self.progress_frame.grid()
        self.component_var.set("正在计算下载大小并检查下载源…")
        self.bytes_var.set("")
        self.progress_message_var.set("")
        self._set_bar_indeterminate()
        self.cancel_button.grid()
        self._set_button_enabled(self.cancel_button, True)
        self.confirm_button.grid_remove()
        self.retry_button.grid_remove()

    def set_plan(self, info: DownloadConfirmInfo) -> None:
        if self._closed:
            return
        self.phase = _CONFIRM_PHASE
        self.confirm_info = info
        self.title("需要下载模型")
        self.heading_var.set("需要下载模型")
        if info.total_bytes is not None:
            total_text = f"约 {format_bytes(info.total_bytes)}"
        else:
            total_text = "大小未知"
        lines = [f"模型：{info.model_name}", "以下组件尚未下载到本地："]
        for component in info.missing_components:
            size_text = format_bytes(component.size_bytes) if component.size_bytes is not None else "大小未知"
            lines.append(f"  • {component.component_id}（version {component.version}，{size_text}）")
        lines.extend(
            [
                f"下载大小：{total_text}",
                f"下载到：{info.destination}",
                f"下载源：{info.source_text}",
                f"说明：{info.note}",
            ]
        )
        self._set_details("\n".join(lines))
        self.progress_frame.grid_remove()
        self.details_text.grid()
        self.cancel_button.grid()
        self._set_button_enabled(self.cancel_button, True)
        self.confirm_button.grid()
        self._set_button_enabled(self.confirm_button, True)
        self.retry_button.grid_remove()
        try:
            self.confirm_button.focus_set()
        except tk.TclError:
            pass

    def show_downloading(self, total_bytes: int | None) -> None:
        if self._closed:
            return
        self.phase = _DOWNLOADING_PHASE
        self.error_message = None
        self._total_bytes = total_bytes
        self.last_event = None
        self.title("正在下载模型")
        self.heading_var.set(f"正在下载模型：{self.model_name}")
        self.details_text.grid_remove()
        self.progress_frame.grid()
        self.component_var.set("准备下载…")
        self.bytes_var.set(
            f"已下载 0 B / {format_bytes(total_bytes)}" if total_bytes is not None else "已下载 0 B"
        )
        self.progress_message_var.set("")
        self._set_bar_determinate(0.0 if total_bytes is not None else None)
        self.cancel_button.grid()
        self.cancel_button.configure(text="取消")
        self._set_button_enabled(self.cancel_button, True)
        self.confirm_button.grid_remove()
        self.retry_button.grid_remove()

    def set_cancelling(self, message: str) -> None:
        if self._closed:
            return
        self.phase = _CANCELLING_PHASE
        self.cancel_button.configure(text="正在取消…")
        self._set_button_enabled(self.cancel_button, False)
        self.confirm_button.grid_remove()
        self.retry_button.grid_remove()
        if self.error_message is not None:
            # Error phase has no progress area: reuse details text for cancellation.
            self._set_details(f"{message}\n请稍候，正在等待下载线程安全退出…")
            self.details_text.grid()
            self.progress_frame.grid_remove()
        else:
            self.progress_message_var.set(message)

    def set_error(self, message: str, downloaded_bytes: int, total_bytes: int | None) -> None:
        if self._closed:
            return
        self._stop_bar()
        self.phase = _ERROR_PHASE
        self.error_message = message
        self.title("下载失败")
        self.heading_var.set("下载失败")
        downloaded_text = format_bytes(downloaded_bytes)
        if total_bytes is not None:
            downloaded_text += f" / {format_bytes(total_bytes)}"
        self._set_details(
            "\n".join(
                [
                    f"模型：{self.model_name}",
                    f"错误：{message}",
                    f"已下载：{downloaded_text}",
                    "可以点击“重试”重新下载，或点击“取消”放弃本次下载。",
                ]
            )
        )
        self.details_text.grid()
        self.progress_frame.grid_remove()
        self.cancel_button.grid()
        self.cancel_button.configure(text="取消")
        self._set_button_enabled(self.cancel_button, True)
        self.confirm_button.grid_remove()
        self.retry_button.grid()
        self._set_button_enabled(self.retry_button, True)

    def update_progress(self, event: DownloadProgressEvent) -> None:
        if self._closed or self.phase not in (_DOWNLOADING_PHASE, _CANCELLING_PHASE):
            return
        self.last_event = event
        if event.overall_bytes_total is not None:
            self._total_bytes = event.overall_bytes_total
            self._set_bar_determinate(event.overall_percent or 0.0)
        else:
            self._set_bar_determinate(None)
        if self.phase == _DOWNLOADING_PHASE:
            component_percent = event.component_percent
            percent_text = f"（{component_percent:.0f}%）" if component_percent is not None else ""
            self.component_var.set(
                f"正在下载 {event.component_index}/{event.component_count}："
                f"{event.component_id}{percent_text}"
            )
            self.bytes_var.set(format_progress_bytes(event))
            self.progress_message_var.set(event.message or "正在下载…")

    # ------------------------------------------------------------- helpers

    def _set_details(self, text: str) -> None:
        self.details_text.configure(state="normal")
        self.details_text.delete("1.0", "end")
        self.details_text.insert("1.0", text)
        self.details_text.configure(state="disabled")

    def _set_button_enabled(self, button: ttk.Button, enabled: bool) -> None:
        try:
            if enabled:
                button.state(["!disabled"])
            else:
                button.state(["disabled"])
        except tk.TclError:
            pass

    def _stop_bar(self) -> None:
        if self._bar_running:
            try:
                self.progress_bar.stop()
            except tk.TclError:
                pass
            self._bar_running = False

    def _set_bar_indeterminate(self) -> None:
        self._stop_bar()
        self.progress_bar.configure(mode="indeterminate", maximum=100.0, value=0.0)
        try:
            self.progress_bar.start(12)
            self._bar_running = True
        except tk.TclError:
            pass

    def _set_bar_determinate(self, value: float | None) -> None:
        if value is None:
            if not self._bar_running or str(self.progress_bar.cget("mode")) != "indeterminate":
                self._set_bar_indeterminate()
            return
        self._stop_bar()
        mode = str(self.progress_bar.cget("mode"))
        if mode != "determinate":
            self.progress_bar.configure(mode="determinate", maximum=100.0)
        self.progress_bar.configure(value=max(0.0, min(100.0, float(value))))

    # ------------------------------------------------------------- callbacks

    def _confirm_clicked(self) -> None:
        if self.phase != _CONFIRM_PHASE:
            return
        self._on_confirm(self.flow_id)

    def _cancel_clicked(self) -> None:
        if self._closed or self.phase in (_CANCELLING_PHASE, _CLOSED_PHASE):
            return
        self._on_cancel(self.flow_id)

    def _retry_clicked(self) -> None:
        if self.phase != _ERROR_PHASE:
            return
        self._on_retry(self.flow_id)

    def _on_close_requested(self) -> None:
        self._cancel_clicked()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.phase = _CLOSED_PHASE
        self._stop_bar()
        try:
            self.grab_release()
        except tk.TclError:
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass


__all__ = [
    "DownloadDialog",
    "format_bytes",
    "format_eta",
    "format_speed",
    "format_progress_bytes",
]
