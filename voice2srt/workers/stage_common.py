"""Utilities shared by the ASR/alignment stage subprocess entry points."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from voice2srt.config import SAMPLE_RATE
from voice2srt.core.errors import Voice2SRTError
from voice2srt.inference_runtime import (
    collect_vram_metrics,
    translate_inference_exception,
)

StatusCallback = Callable[[dict[str, Any]], None]


class StageRequestError(ValueError):
    """Malformed stage request JSON / chunk ranges."""


def write_json_atomic(path: Path | str, data: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.parent / f".{target.name}.{uuid4().hex}.tmp"
    try:
        with open(temp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    except BaseException:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_json_file(path: Path | str) -> dict[str, Any]:
    target = Path(path)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StageRequestError(f"无法读取 JSON 文件 {target}：{exc}") from exc
    if not isinstance(data, dict):
        raise StageRequestError(f"JSON 顶层必须是对象：{target}")
    return data


def write_status(path: Path | str | None, status: Mapping[str, Any]) -> None:
    if not path:
        return
    try:
        write_json_atomic(path, status)
    except Exception:  # noqa: BLE001 - progress output must never abort the stage
        pass


def load_pcm_memmap(pcm_path: Path | str) -> tuple[np.memmap, int]:
    path = Path(pcm_path)
    if not path.is_file():
        raise StageRequestError(f"找不到解码 PCM 文件：{path}")
    size = path.stat().st_size
    if size <= 0 or size % 4 != 0:
        raise StageRequestError(f"PCM 文件长度无效（应为 4 字节 float32 的整数倍）：{path}")
    total_samples = size // 4
    try:
        pcm = np.memmap(path, dtype=np.dtype("<f4"), mode="r", shape=(total_samples,))
    except (OSError, ValueError) as exc:
        raise StageRequestError(f"无法打开 PCM 文件 {path}：{exc}") from exc
    return pcm, total_samples


def close_memmap(pcm: object) -> None:
    mm = getattr(pcm, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except (BufferError, OSError):
            pass


def parse_chunk_range(
    chunk: Mapping[str, Any],
    total_samples: int,
    *,
    require_text: bool = False,
) -> tuple[int, int, int]:
    if not isinstance(chunk, Mapping):
        raise StageRequestError("分块条目必须是对象")
    index = chunk.get("index")
    start = chunk.get("start_sample")
    end = chunk.get("end_sample")
    for name, value in (("index", index), ("start_sample", start), ("end_sample", end)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise StageRequestError(f"分块字段 {name} 必须是整数")
    if index < 0:
        raise StageRequestError("分块 index 不能为负")
    if start < 0 or end <= start or end > total_samples:
        raise StageRequestError(
            f"分块 {index} 采样范围无效：[{start}, {end})，总采样数 {total_samples}"
        )
    if require_text and not isinstance(chunk.get("text", ""), str):
        raise StageRequestError(f"分块 {index} 的 text 必须是字符串")
    return index, start, end


def load_request(
    request: Mapping[str, Any],
    *,
    expected_stage: str,
) -> tuple[Path, Mapping[str, Any], Mapping[str, Any], list[dict[str, Any]]]:
    if not isinstance(request, Mapping):
        raise StageRequestError("请求必须是 JSON 对象")
    if request.get("schema_version") != 1:
        raise StageRequestError(f"不支持的阶段请求 schema_version：{request.get('schema_version')!r}")
    if request.get("stage") not in (None, expected_stage):
        raise StageRequestError(f"阶段请求类型不匹配：期望 {expected_stage}，实际 {request.get('stage')!r}")
    sample_rate = request.get("sample_rate", SAMPLE_RATE)
    if sample_rate != SAMPLE_RATE:
        raise StageRequestError(f"阶段请求采样率必须是 {SAMPLE_RATE} Hz")
    pcm_path = request.get("pcm_path")
    if not isinstance(pcm_path, str) or not pcm_path.strip():
        raise StageRequestError("阶段请求缺少 pcm_path")
    component = request.get("component")
    if not isinstance(component, Mapping):
        raise StageRequestError("阶段请求缺少 component 对象")
    if not isinstance(component.get("adapter"), str) or not component["adapter"].strip():
        raise StageRequestError("阶段请求 component.adapter 无效")
    if not isinstance(component.get("model_dir"), str) or not component["model_dir"].strip():
        raise StageRequestError("阶段请求 component.model_dir 无效")
    options = request.get("options") or {}
    if not isinstance(options, Mapping):
        raise StageRequestError("阶段请求 options 必须是对象")
    chunks = request.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise StageRequestError("阶段请求 chunks 必须是非空数组")
    if not all(isinstance(item, dict) for item in chunks):
        raise StageRequestError("阶段请求 chunks 条目必须是对象")
    return Path(pcm_path), component, options, list(chunks)


def process_metrics(
    *,
    stage: str,
    device: str | None,
    dtype: str | None,
    load_s: float,
    infer_s: float,
    total_s: float,
    chunk_count: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "stage": stage,
        "process": {
            "pid": os.getpid(),
            "python": platform.python_version(),
            "executable": sys.executable,
        },
        "device": device,
        "dtype": dtype,
        "load_s": round(load_s, 3),
        "infer_s": round(infer_s, 3),
        "total_s": round(total_s, 3),
        "chunk_count": chunk_count,
    }
    metrics.update(collect_vram_metrics(device))
    if extra:
        metrics.update(extra)
    return metrics


def make_error_payload(
    stage: str,
    exc: BaseException,
    *,
    action: str,
    with_traceback: bool = True,
) -> dict[str, Any]:
    translated = translate_inference_exception(exc, action=action)
    detail = ""
    if with_traceback:
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=8))[-2000:]
    return {
        "schema_version": 1,
        "stage": stage,
        "error": {
            "type": type(translated).__name__,
            "message": str(translated),
            "detail": detail,
            "original_type": type(exc).__name__,
        },
        "metrics": {"process": {"pid": os.getpid()}},
    }


def stage_cli_main(
    stage: str,
    execute: Callable[..., dict[str, Any]],
    *,
    action: str,
    argv: list[str] | None = None,
) -> int:
    """Shared command-line entry for ``asr_stage`` / ``align_stage``.

    Writes a success JSON to ``--result`` or an error JSON to ``--error`` and
    exits 0/1. Status updates go to ``--status`` when supplied.
    """
    parser = argparse.ArgumentParser(prog=f"voice2srt.workers.{stage}_stage")
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--error", required=True)
    parser.add_argument("--status", default=None)
    args = parser.parse_args(argv)
    status_path = args.status
    started = time.perf_counter()

    def on_status(status: Mapping[str, Any]) -> None:
        payload = {"stage": stage, "elapsed_s": round(time.perf_counter() - started, 3)}
        payload.update(status)
        write_status(status_path, payload)

    try:
        request = read_json_file(args.request)
        result = execute(request, status_callback=on_status)
        write_json_atomic(args.result, result)
        try:
            Path(args.error).unlink(missing_ok=True)
        except OSError:
            pass
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must always write a readable error
        write_status(status_path, {"stage": stage, "phase": "error", "error": str(exc)})
        try:
            write_json_atomic(args.error, make_error_payload(stage, exc, action=action))
        except OSError:
            pass
        try:
            print(f"[{stage}] {type(exc).__name__}: {exc}", file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass
        return 1


__all__ = [
    "StageRequestError",
    "StatusCallback",
    "close_memmap",
    "load_pcm_memmap",
    "load_request",
    "make_error_payload",
    "parse_chunk_range",
    "process_metrics",
    "read_json_file",
    "stage_cli_main",
    "write_json_atomic",
    "write_status",
]
