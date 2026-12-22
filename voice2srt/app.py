"""Application bootstrap: load config, create ModelManager and open the Tk window."""

from __future__ import annotations

import logging
import sys
import tkinter as tk
from pathlib import Path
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


def run_smoke(
    audio_path: str,
    output_dir: str,
    result_path: str,
    *,
    model_id: str | None = None,
    timeout_s: float = 600.0,
) -> int:
    """Real-window/real-pipeline smoke test for packaged builds.

    Creates the normal MainWindow, selects an already-local model, starts a
    real job on ``audio_path``, pumps the Tk event loop until the controller
    returns to IDLE, and writes a JSON report to ``result_path``. Modal error
    dialogs are replaced by recorded errors so the run is non-interactive.
    """
    import json
    import time

    from voice2srt.core.state import UiState

    result: dict[str, object] = {
        "success": False,
        "frozen": bool(getattr(sys, "frozen", False)),
        "executable": sys.executable,
        "audio_path": str(Path(audio_path)),
        "output_dir": str(Path(output_dir)),
        "errors": [],
    }
    report_path = Path(result_path)

    def write_result() -> None:
        try:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    try:
        window = create_window()
    except Exception as exc:  # noqa: BLE001 - smoke must always write its report
        result["errors"] = [{"title": "startup", "message": str(exc)}]
        write_result()
        return 1

    errors: list[dict[str, str]] = []
    window.show_error = lambda title, message: errors.append(  # type: ignore[method-assign]
        {"title": str(title), "message": str(message)}
    )
    window.confirm_overwrite = lambda path: True  # type: ignore[method-assign]
    controller = window.controller
    assert controller is not None
    paths = window.manager.paths
    result["paths"] = {
        "config_dir": str(paths.config_dir),
        "models_dir": str(paths.models_dir),
        "logs_dir": str(paths.logs_dir),
        "temp_dir": str(paths.temp_dir),
    }
    result["models_toml_exists"] = paths.models_config_path.is_file()

    wanted = model_id or "qwen3-asr-0.6b"
    option = next((item for item in window.manager.options if item.id == wanted), None)
    if option is None or not option.is_local:
        option = next((item for item in window.manager.options if item.is_local), None)
    if option is None or not option.is_local:
        result["options"] = [
            {"id": item.id, "label": item.label, "is_local": item.is_local}
            for item in window.manager.options
        ]
        result["component_statuses"] = {
            component_id: {
                "ready": status.ready,
                "reason": status.reason,
                "path": str(status.path),
            }
            for component_id, status in getattr(window.manager, "_component_status", {}).items()
        }
        result["catalog_errors"] = [
            {"level": str(issue.level), "code": issue.code, "message": issue.message}
            for issue in window.manager.errors
        ]
        result["catalog_warnings"] = [
            {"level": str(issue.level), "code": issue.code, "message": issue.message}
            for issue in window.manager.warnings
        ]
        result["errors"] = [
            {
                "title": "model",
                "message": f"没有可用的本地模型（期望 {wanted}）；请先下载或预置模型目录",
            }
        ]
        write_result()
        try:
            window._on_close()
        except Exception:  # noqa: BLE001
            pass
        return 1

    try:
        if window.manager.selected_model_id != option.id:
            controller.select_model_requested(option.id)
        audio = Path(audio_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        window._audio_path = audio
        window.audio_var.set(str(audio))
        window._output_dir = out_dir
        window.output_dir_var.set(str(out_dir))
        result["model_id"] = option.id
        result["model_label"] = option.label
        result["selected_model_id"] = window.manager.selected_model_id
        started = time.perf_counter()
        if not controller.request_start(audio, out_dir, True):
            result["errors"] = errors or [
                {"title": "request_start", "message": "controller.request_start 返回 False"}
            ]
            write_result()
            try:
                window._on_close()
            except Exception:  # noqa: BLE001
                pass
            return 1
    except Exception as exc:  # noqa: BLE001
        result["errors"] = errors + [{"title": "startup", "message": str(exc)}]
        write_result()
        try:
            window._on_close()
        except Exception:  # noqa: BLE001
            pass
        return 1

    exit_code = 1

    def finish(code: int) -> None:
        nonlocal exit_code
        exit_code = code
        result["elapsed_s"] = round(time.perf_counter() - started, 2)
        result["errors"] = errors
        output_path = controller.last_output_path
        if output_path is not None and Path(output_path).is_file():
            raw = Path(output_path).read_bytes()
            text = raw.decode("utf-8-sig", errors="replace")
            blocks = [block for block in text.replace("\r\n", "\n").split("\n\n") if block.strip()]
            multiline = sum(1 for block in blocks if len(block.splitlines()) > 3)
            result["output_path"] = str(output_path)
            result["output_bytes"] = len(raw)
            result["cue_count"] = len(blocks)
            result["multiline_blocks"] = multiline
            result["utf8_bom"] = raw.startswith(b"\xef\xbb\xbf")
            result["crlf"] = b"\r\n" in raw
        result["success"] = code == 0 and not errors and bool(result.get("output_path"))
        result["final_status"] = window.status_var.get()
        try:
            result["log"] = window.log_text.get("1.0", "end").strip().splitlines()[-40:]
        except Exception:  # noqa: BLE001
            result["log"] = []
        write_result()
        try:
            window._on_close()
        except Exception:  # noqa: BLE001
            try:
                window.destroy()
            except Exception:  # noqa: BLE001
                pass

    def poll() -> None:
        if controller.state is UiState.IDLE:
            ok = (
                not errors
                and controller.last_output_path is not None
                and Path(controller.last_output_path).is_file()
            )
            finish(0 if ok else 1)
            return
        if time.perf_counter() - started > timeout_s:
            errors.append({"title": "timeout", "message": f"smoke 超时（{timeout_s:.0f} 秒）"})
            controller.cancel_current()
            finish(1)
            return
        window.after(100, poll)

    window.after(100, poll)
    window.mainloop()
    return exit_code


__all__ = ["create_window", "main", "run_smoke"]
