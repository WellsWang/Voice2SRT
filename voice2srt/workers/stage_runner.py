"""Main-process supervisor for ASR/alignment stage subprocesses.

Starts each stage as a separate Python process, passes requests through temp
JSON files, polls for cancellation/status, and converts exit codes, stderr or
the stage's structured error file into readable core exceptions. ASR and
alignment never share a CUDA context because the ASR process exits before the
alignment process starts.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice2srt.core.errors import (
    AlignmentError,
    ModelInferenceError,
    ModelLoadError,
    ModelOutOfMemoryError,
    ProcessingCancelled,
    Voice2SRTError,
)
from voice2srt.core.models import AlignedUnit
from voice2srt.inference_runtime import apply_offline_environment, is_oom_error, oom_message
from voice2srt.workers.stage_common import read_json_file, write_json_atomic

StatusCallback = Callable[[Mapping[str, Any]], None]
_TERMINATE_TIMEOUT_SECONDS = 3.0
_STAGE_LABELS = {"asr": "语音识别", "align": "强制对齐"}


@dataclass(frozen=True)
class AsrStageChunk:
    index: int
    text: str
    language: str


@dataclass(frozen=True)
class AsrStageOutput:
    chunks: tuple[AsrStageChunk, ...]
    metrics: dict[str, Any]
    raw: dict[str, Any]


@dataclass(frozen=True)
class AlignStageChunk:
    index: int
    language_used: str
    units: tuple[AlignedUnit, ...]
    mode: str = "direct"
    attempts: int = 1


@dataclass(frozen=True)
class AlignStageOutput:
    chunks: tuple[AlignStageChunk, ...]
    metrics: dict[str, Any]
    raw: dict[str, Any]


def _terminate_process(process: subprocess.Popen[Any]) -> None:
    try:
        if process.poll() is not None:
            return
        process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=_TERMINATE_TIMEOUT_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.wait(timeout=_TERMINATE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def exception_from_stage_error(payload: Mapping[str, Any], *, stage: str) -> Voice2SRTError:
    """Reconstruct a readable core exception from a stage error JSON payload."""
    label = _STAGE_LABELS.get(stage, stage)
    error = payload.get("error")
    if not isinstance(error, Mapping):
        return ModelInferenceError(f"{label}子进程返回了无效的错误信息")
    type_name = str(error.get("type") or "ModelInferenceError")
    message = str(error.get("message") or f"{label}失败")
    if type_name == "ModelOutOfMemoryError":
        return ModelOutOfMemoryError(message)
    if type_name == "ModelLoadError":
        return ModelLoadError(message)
    if type_name == "ModelInferenceError":
        return ModelInferenceError(message)
    if type_name in ("AlignmentError", "AlignmentValidationError"):
        return AlignmentError(message)
    if type_name == "ProcessingCancelled":
        return ProcessingCancelled(message)
    return ModelInferenceError(f"{label}失败：{message}")


def classify_process_failure(stage: str, returncode: int, stderr_text: str) -> Voice2SRTError:
    """Translate a crash/exit code + stderr into a readable core exception."""
    label = _STAGE_LABELS.get(stage, stage)
    if is_oom_error(stderr_text):
        return ModelOutOfMemoryError(oom_message(label))
    summary = stderr_text.strip()
    if len(summary) > 800:
        summary = "…" + summary[-799:]
    if not summary:
        summary = "无错误输出"
    return ModelInferenceError(f"{label}子进程异常退出（退出码 {returncode}）：{summary}")


STAGE_FLAG = "--voice2srt-stage"


def build_stage_command(
    stage: str,
    request_path: Path | str,
    result_path: Path | str,
    error_path: Path | str,
    status_path: Path | str,
    *,
    python_executable: str | None = None,
    frozen: bool | None = None,
) -> list[str]:
    """Build the child-process command for a stage (source or frozen app)."""
    python_exe = python_executable or sys.executable
    stage_args = [
        "--request",
        str(request_path),
        "--result",
        str(result_path),
        "--error",
        str(error_path),
        "--status",
        str(status_path),
    ]
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else bool(frozen)
    if is_frozen and python_executable is None:
        return [python_exe, STAGE_FLAG, stage, *stage_args]
    return [python_exe, "-m", f"voice2srt.workers.{stage}_stage", *stage_args]


def _build_child_env(env: Mapping[str, str] | None) -> dict[str, str]:
    child_env = dict(os.environ if env is None else env)
    apply_offline_environment(child_env)
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env.setdefault("PYTHONUTF8", "1")
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "voice2srt").is_dir():
        existing = child_env.get("PYTHONPATH", "")
        parts = [part for part in existing.split(os.pathsep) if part]
        if str(repo_root) not in parts:
            parts.insert(0, str(repo_root))
            child_env["PYTHONPATH"] = os.pathsep.join(parts)
    return child_env


def _read_json_safely(path: Path) -> dict[str, Any] | None:
    try:
        return read_json_file(path)
    except Exception:  # noqa: BLE001
        return None


def run_stage_process(
    stage: str,
    request: Mapping[str, Any],
    workspace: Path | str,
    *,
    python_executable: str | None = None,
    cancel_event: Any = None,
    poll_interval: float = 0.05,
    env: Mapping[str, str] | None = None,
    status_callback: StatusCallback | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run one stage subprocess and return its parsed result JSON object."""
    if stage not in _STAGE_LABELS:
        raise ValueError(f"未知阶段：{stage!r}")
    if poll_interval <= 0:
        raise ValueError("poll_interval 必须大于 0")
    label = _STAGE_LABELS[stage]
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingCancelled(f"已取消{label}阶段")

    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    request_path = work / f"{stage}_request.json"
    result_path = work / f"{stage}_result.json"
    error_path = work / f"{stage}_error.json"
    status_path = work / f"{stage}_status.json"
    stdout_path = work / f"{stage}_stdout.log"
    stderr_path = work / f"{stage}_stderr.log"
    for stale in (result_path, error_path, status_path, stdout_path, stderr_path):
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass
    write_json_atomic(request_path, request)

    command = build_stage_command(
        stage,
        request_path,
        result_path,
        error_path,
        status_path,
        python_executable=python_executable,
    )
    child_env = _build_child_env(env)
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    returncode: int
    with open(stdout_path, "wb") as out_handle, open(stderr_path, "wb") as err_handle:
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed interpreter + module, no shell
                command,
                stdin=subprocess.DEVNULL,
                stdout=out_handle,
                stderr=err_handle,
                env=child_env,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise ModelInferenceError(f"无法启动{label}子进程：{exc}") from exc

        started = time.monotonic()
        last_status_signature: tuple[int, int] | None = None
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process(process)
                    raise ProcessingCancelled(f"已取消{label}阶段")
                try:
                    stat = status_path.stat()
                    signature = (stat.st_mtime_ns, stat.st_size)
                except OSError:
                    signature = None
                if signature is not None and signature != last_status_signature:
                    last_status_signature = signature
                    status = _read_json_safely(status_path)
                    if isinstance(status, dict) and status_callback is not None:
                        try:
                            status_callback(status)
                        except Exception:  # noqa: BLE001 - progress observer must not break the job
                            pass
                polled = process.poll()
                if polled is not None:
                    returncode = int(polled)
                    break
                if timeout is not None and (time.monotonic() - started) > timeout:
                    _terminate_process(process)
                    raise ModelInferenceError(f"{label}阶段超时（超过 {timeout:.1f} 秒）")
                time.sleep(poll_interval)
        finally:
            if process.poll() is None:
                _terminate_process(process)

    stderr_text = ""
    try:
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass

    error_payload = _read_json_safely(error_path)
    if error_payload is not None:
        raise exception_from_stage_error(error_payload, stage=stage)
    if returncode == 0:
        result_payload = _read_json_safely(result_path)
        if result_payload is None:
            summary = stderr_text.strip()[-400:]
            detail = f"：{summary}" if summary else ""
            raise ModelInferenceError(f"{label}子进程未生成有效结果文件{detail}")
        return result_payload
    raise classify_process_failure(stage, returncode, stderr_text)


def _parse_asr_output(raw: Mapping[str, Any]) -> AsrStageOutput:
    chunks_raw = raw.get("chunks")
    if not isinstance(chunks_raw, list):
        raise ModelInferenceError("识别子进程结果格式无效：缺少 chunks 数组")
    chunks: list[AsrStageChunk] = []
    for item in chunks_raw:
        if not isinstance(item, Mapping):
            raise ModelInferenceError("识别子进程结果格式无效：chunk 条目必须是对象")
        index = item.get("index")
        text = item.get("text")
        language = item.get("language", "")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ModelInferenceError("识别子进程结果格式无效：chunk.index 必须是整数")
        if not isinstance(text, str) or not isinstance(language, str):
            raise ModelInferenceError("识别子进程结果格式无效：chunk.text/language 必须是字符串")
        chunks.append(AsrStageChunk(index=index, text=text, language=language))
    metrics_raw = raw.get("metrics")
    metrics = dict(metrics_raw) if isinstance(metrics_raw, Mapping) else {}
    return AsrStageOutput(chunks=tuple(chunks), metrics=metrics, raw=dict(raw))


def _parse_align_output(raw: Mapping[str, Any]) -> AlignStageOutput:
    chunks_raw = raw.get("chunks")
    if not isinstance(chunks_raw, list):
        raise ModelInferenceError("对齐子进程结果格式无效：缺少 chunks 数组")
    chunks: list[AlignStageChunk] = []
    for item in chunks_raw:
        if not isinstance(item, Mapping):
            raise ModelInferenceError("对齐子进程结果格式无效：chunk 条目必须是对象")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ModelInferenceError("对齐子进程结果格式无效：chunk.index 必须是整数")
        language_used = str(item.get("language_used", "") or "")
        units_raw = item.get("units")
        if not isinstance(units_raw, list):
            raise ModelInferenceError("对齐子进程结果格式无效：chunk.units 必须是数组")
        units: list[AlignedUnit] = []
        for unit_item in units_raw:
            if not isinstance(unit_item, Mapping):
                raise ModelInferenceError("对齐子进程结果格式无效：unit 条目必须是对象")
            try:
                confidence_value = unit_item.get("confidence")
                confidence = float(confidence_value) if confidence_value is not None else None
                units.append(
                    AlignedUnit(
                        text=str(unit_item["text"]),
                        char_start=int(unit_item["char_start"]),
                        char_end=int(unit_item["char_end"]),
                        start_sample=int(unit_item["start_sample"]),
                        end_sample=int(unit_item["end_sample"]),
                        confidence=confidence,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ModelInferenceError(f"对齐子进程结果中的对齐单元无效：{exc}") from exc
        mode = str(item.get("mode", "direct") or "direct")
        attempts_raw = item.get("attempts", 1)
        attempts = int(attempts_raw) if isinstance(attempts_raw, int) and not isinstance(attempts_raw, bool) else 1
        chunks.append(
            AlignStageChunk(
                index=index,
                language_used=language_used,
                units=tuple(units),
                mode=mode,
                attempts=attempts,
            )
        )
    metrics_raw = raw.get("metrics")
    metrics = dict(metrics_raw) if isinstance(metrics_raw, Mapping) else {}
    return AlignStageOutput(chunks=tuple(chunks), metrics=metrics, raw=dict(raw))


class StageRunner:
    """Typed main-process interface to the isolated ASR and alignment stages."""

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        env: Mapping[str, str] | None = None,
        poll_interval: float = 0.05,
    ) -> None:
        self.python_executable = python_executable
        self.env = env
        self.poll_interval = poll_interval

    def run_asr(
        self,
        request: Mapping[str, Any],
        workspace: Path | str,
        *,
        cancel_event: Any = None,
        status_callback: StatusCallback | None = None,
        timeout: float | None = None,
    ) -> AsrStageOutput:
        raw = run_stage_process(
            "asr",
            request,
            workspace,
            python_executable=self.python_executable,
            cancel_event=cancel_event,
            poll_interval=self.poll_interval,
            env=self.env,
            status_callback=status_callback,
            timeout=timeout,
        )
        return _parse_asr_output(raw)

    def run_align(
        self,
        request: Mapping[str, Any],
        workspace: Path | str,
        *,
        cancel_event: Any = None,
        status_callback: StatusCallback | None = None,
        timeout: float | None = None,
    ) -> AlignStageOutput:
        raw = run_stage_process(
            "align",
            request,
            workspace,
            python_executable=self.python_executable,
            cancel_event=cancel_event,
            poll_interval=self.poll_interval,
            env=self.env,
            status_callback=status_callback,
            timeout=timeout,
        )
        return _parse_align_output(raw)


__all__ = [
    "STAGE_FLAG",
    "AlignStageChunk",
    "AlignStageOutput",
    "AsrStageChunk",
    "AsrStageOutput",
    "StageRunner",
    "build_stage_command",
    "classify_process_failure",
    "exception_from_stage_error",
    "run_stage_process",
]
