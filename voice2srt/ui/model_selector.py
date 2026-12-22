"""Reusable 'identify model' row: dropdown, refresh/open-config, status and issue bar."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Sequence
from tkinter import ttk

from voice2srt.models.manager import ModelOption


class ModelSelector(ttk.Frame):
    """Read-only model combobox plus config helpers and an expandable error bar.

    The combobox displays ``ModelOption.label`` (already including the
    ``（本地）`` suffix when applicable) while all callbacks/selection use
    ``model_id``. Before each dropdown is shown, ``on_before_dropdown`` is
    invoked (Combobox ``postcommand``) so the controller can hot-reload
    ``models.toml`` without restarting the app.
    """

    def __init__(
        self,
        parent: tk.Misc,
        *,
        on_model_chosen: Callable[[str], None],
        on_before_dropdown: Callable[[], None],
        on_refresh: Callable[[], None],
        on_open_config: Callable[[], None],
    ) -> None:
        super().__init__(parent)
        self._on_model_chosen = on_model_chosen
        self._on_before_dropdown = on_before_dropdown
        self._on_refresh = on_refresh
        self._on_open_config = on_open_config
        self._model_options: tuple[ModelOption, ...] = ()
        self._selected_model_id: str | None = None
        self._messages: tuple[str, ...] = ()
        self._config_error: str | None = None
        self._enabled = True
        self._details_window: tk.Toplevel | None = None

        self.columnconfigure(1, weight=1)

        ttk.Label(self, text="识别模型").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 4))
        self.combo = ttk.Combobox(self, state="readonly", width=34, postcommand=self._before_dropdown)
        self.combo.grid(row=0, column=1, sticky="ew", pady=(0, 4))
        self.combo.bind("<<ComboboxSelected>>", self._selected)
        self.refresh_button = ttk.Button(
            self, text="刷新模型列表", command=self._on_refresh, width=13
        )
        self.refresh_button.grid(row=0, column=2, sticky="e", padx=(8, 0), pady=(0, 4))

        helper = ttk.Frame(self)
        helper.grid(row=1, column=1, columnspan=2, sticky="ew")
        helper.columnconfigure(1, weight=1)
        self.open_config_button = ttk.Button(
            helper, text="打开模型配置", command=self._on_open_config, width=13
        )
        self.open_config_button.grid(row=0, column=0, sticky="w")
        self.status_var = tk.StringVar(value="")
        self.status_label = ttk.Label(helper, textvariable=self.status_var, wraplength=520)
        self.status_label.grid(row=0, column=1, sticky="w", padx=(8, 0))

        self.message_frame = ttk.Frame(self)
        self.message_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.message_frame.columnconfigure(0, weight=1)
        self.message_var = tk.StringVar(value="")
        self.message_label = ttk.Label(
            self.message_frame,
            textvariable=self.message_var,
            foreground="#b45309",
            wraplength=620,
            justify="left",
        )
        self.message_label.grid(row=0, column=0, sticky="w")
        self.details_button = ttk.Button(
            self.message_frame, text="查看详情", command=self._show_details, width=10
        )
        self.details_button.grid(row=0, column=1, sticky="e", padx=(8, 0))
        self.message_frame.grid_remove()

    # ------------------------------------------------------------- public API

    def set_options(self, options: Sequence[ModelOption], selected_model_id: str | None) -> None:
        self._model_options = tuple(options)
        self._selected_model_id = selected_model_id
        labels = [option.label for option in self._model_options]
        self.combo.configure(values=labels, state="readonly" if self._enabled else "disabled")
        index = next(
            (i for i, option in enumerate(self._model_options) if option.id == selected_model_id), None
        )
        if index is None:
            self.combo.set("")
        else:
            self.combo.current(index)

    def set_model_status(self, label: str | None, is_local: bool, message: str | None) -> None:
        if message is not None:
            self.status_var.set(message)
        elif label is None:
            self.status_var.set("")
        elif is_local:
            self.status_var.set("本地模型已就绪，可离线使用")
        else:
            self.status_var.set("尚未下载，选择后将提示下载")

    def set_messages(self, messages: Sequence[str], *, config_error: str | None) -> None:
        self._messages = tuple(messages)
        self._config_error = config_error
        self._update_message_bar()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self.combo.configure(state="readonly" if self._enabled else "disabled")
        for button in (self.refresh_button, self.open_config_button, self.details_button):
            button.state(["!disabled"] if self._enabled else ["disabled"])

    def selected_model_id(self) -> str | None:
        return self._selected_model_id

    # ------------------------------------------------------------- internals

    def _update_message_bar(self) -> None:
        if not self._messages:
            self.message_frame.grid_remove()
            return
        count = len(self._messages)
        if self._config_error:
            summary = f"⚠ 模型配置有误：共 {count} 项问题，当前使用上一次有效清单"
        else:
            summary = f"⚠ 模型配置提示：共 {count} 项（含警告），点击“查看详情”"
        self.message_var.set(summary)
        self.message_frame.grid()
        self.details_button.state(["!disabled"] if self._enabled else ["disabled"])

    def _before_dropdown(self) -> None:
        if not self._enabled:
            return
        self._on_before_dropdown()

    def _selected(self, _event: object | None = None) -> None:
        if not self._enabled:
            return
        index = self.combo.current()
        if 0 <= index < len(self._model_options):
            self._on_model_chosen(self._model_options[index].id)

    def _show_details(self) -> None:
        if not self._messages:
            return
        existing = self._details_window
        if existing is not None:
            try:
                if existing.winfo_exists():
                    existing.lift()
                    existing.focus_set()
                    return
            except tk.TclError:
                pass
        window = tk.Toplevel(self)
        self._details_window = window
        window.title("模型配置问题")
        window.transient(self.winfo_toplevel())
        window.resizable(True, True)
        frame = ttk.Frame(window, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        text = tk.Text(frame, width=80, height=14, wrap="word", font=("Microsoft YaHei UI", 9))
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        text.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        text.insert("1.0", "\n".join(f"• {message}" for message in self._messages))
        text.configure(state="disabled")
        close_button = ttk.Button(frame, text="关闭", command=window.destroy)
        close_button.grid(row=1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        try:
            window.grab_set()
        except tk.TclError:
            pass
        window.focus_set()


__all__ = ["ModelSelector"]
