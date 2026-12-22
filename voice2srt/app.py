"""Application bootstrap: load config, create ModelManager and open the Tk window."""

from __future__ import annotations

import logging
import tkinter as tk
from tkinter import messagebox

from voice2srt.audio.decoder import check_ffmpeg_available
from voice2srt.config import AppConfig, load_app_config
from voice2srt.core.errors import Voice2SRTError
from voice2srt.logging_setup import configure_logging
from voice2srt.models.manager import ModelManager
from voice2srt.tempfiles import purge_stale_workspaces
from voice2srt.ui.controller import ProcessingWork
from voice2srt.ui.main_window import MainWindow
from voice2srt.ui.runner import BackgroundRunner


def create_window(
    config: AppConfig | None = None,
    *,
    runner: BackgroundRunner | None = None,
    processing_work: ProcessingWork | None = None,
) -> MainWindow:
    """Build the real application window (real pipeline, installer, models and config)."""
    cfg = config if config is not None else load_app_config()
    paths = cfg.paths
    paths.ensure_directories()
    configure_logging(logging.INFO, log_file=paths.logs_dir / "voice2srt.log")
    check_ffmpeg_available()  # fail fast with a readable error if bundled FFmpeg is unusable
    purge_stale_workspaces(paths.temp_dir)
    manager = ModelManager(paths, download_config=cfg.download)
    return MainWindow(
        manager,
        download_config=cfg.download,
        keep_punctuation_default=cfg.keep_punctuation_default,
        runner=runner,
        processing_work=processing_work,
        config=cfg,
    )


def main() -> int:
    """Entry point used by ``main.py``."""
    try:
        window = create_window()
    except Voice2SRTError as exc:
        hidden = tk.Tk()
        hidden.withdraw()
        messagebox.showerror("Voice2SRT 启动失败", str(exc), parent=hidden)
        hidden.destroy()
        return 1
    window.mainloop()
    return 0


__all__ = ["create_window", "main"]
