"""ASR stage subprocess: load the local ASR model, transcribe all chunks, exit.

Run as ``python -m voice2srt.workers.asr_stage --request ... --result ...
--error ... [--status ...]``. The subprocess exits after writing its result so
the operating system reclaims all GPU memory before the alignment stage
starts (M0 finding: 1.7B is not fully released inside one CUDA process).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from voice2srt.inference_runtime import (
    apply_offline_environment,
    dtype_name,
    synchronize,
    translate_inference_exception,
)

apply_offline_environment()

from voice2srt.core.errors import ProcessingCancelled  # noqa: E402
from voice2srt.models.adapters import create_asr_adapter  # noqa: E402
from voice2srt.workers.stage_common import (  # noqa: E402
    StageRequestError,
    StatusCallback,
    close_memmap,
    load_pcm_memmap,
    load_request,
    parse_chunk_range,
    process_metrics,
    stage_cli_main,
)

EngineFactory = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]


def _default_engine_factory(component: Mapping[str, Any], options: Mapping[str, Any]) -> Any:
    max_new_tokens = options.get("max_new_tokens", 512)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise StageRequestError("options.max_new_tokens 必须是正整数")
    return create_asr_adapter(
        str(component["adapter"]),
        str(component["model_dir"]),
        device=options.get("device"),
        max_new_tokens=max_new_tokens,
    )


def _model_label(component: Mapping[str, Any]) -> str:
    model_dir = str(component.get("model_dir") or "")
    name = Path(model_dir).name if model_dir else ""
    return name or str(component.get("id") or "")


def execute_asr_stage(
    request: Mapping[str, Any],
    *,
    engine_factory: EngineFactory | None = None,
    status_callback: StatusCallback | None = None,
) -> dict[str, Any]:
    """Execute one ASR stage request and return the result JSON object."""
    total_started = time.perf_counter()
    pcm_path, component, options, raw_chunks = load_request(request, expected_stage="asr")
    model_label = _model_label(component)
    factory = engine_factory or _default_engine_factory

    pcm = None
    try:
        pcm, total_samples = load_pcm_memmap(pcm_path)
        parsed_chunks: list[tuple[int, int, int]] = []
        seen_indexes: set[int] = set()
        for chunk in raw_chunks:
            index, start, end = parse_chunk_range(chunk, total_samples)
            if index in seen_indexes:
                raise StageRequestError(f"阶段请求包含重复的分块序号：{index}")
            seen_indexes.add(index)
            parsed_chunks.append((index, start, end))

        device_for_metrics = options.get("device")
        if status_callback is not None:
            status_callback(
                {"phase": "loading", "current": 0, "total": len(parsed_chunks), "message": f"正在加载识别模型：{model_label}"}
            )

        try:
            engine = factory(component, options)
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(exc, action="加载识别模型", model_label=model_label) from exc

        load_started = time.perf_counter()
        load_fn = getattr(engine, "load", None)
        if callable(load_fn):
            try:
                load_fn()
            except ProcessingCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raise translate_inference_exception(exc, action="加载识别模型", model_label=model_label) from exc
        engine_device = getattr(engine, "device", None) or device_for_metrics
        if engine_device is not None:
            synchronize(str(engine_device))
        load_s = time.perf_counter() - load_started
        device_for_metrics = engine_device or device_for_metrics
        engine_dtype = getattr(engine, "dtype", None)
        dtype_label = dtype_name(engine_dtype) if engine_dtype is not None else None

        if status_callback is not None:
            status_callback(
                {"phase": "running", "current": 0, "total": len(parsed_chunks), "message": "正在识别分块"}
            )

        results: list[dict[str, Any]] = []
        infer_started = time.perf_counter()
        for position, (index, start, end) in enumerate(parsed_chunks, start=1):
            audio = np.array(pcm[start:end], dtype=np.float32, copy=True)
            if not audio.flags.c_contiguous:
                audio = np.ascontiguousarray(audio)
            chunk_started = time.perf_counter()
            try:
                raw = engine.transcribe(audio, 16000)
            except ProcessingCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raise translate_inference_exception(exc, action="语音识别", model_label=model_label) from exc
            if engine_device is not None:
                synchronize(str(engine_device))
            chunk_infer_s = time.perf_counter() - chunk_started
            text = str(getattr(raw, "text", "") or "").strip()
            language = str(getattr(raw, "language", "") or "").strip()
            results.append(
                {
                    "index": index,
                    "start_sample": start,
                    "end_sample": end,
                    "text": text,
                    "language": language,
                    "infer_s": round(chunk_infer_s, 3),
                }
            )
            if status_callback is not None:
                status_callback(
                    {
                        "phase": "running",
                        "current": position,
                        "total": len(parsed_chunks),
                        "message": f"已识别第 {position}/{len(parsed_chunks)} 块",
                    }
                )
        infer_s = time.perf_counter() - infer_started
        total_s = time.perf_counter() - total_started

        extra: dict[str, Any] = {}
        metrics_fn = getattr(engine, "metrics", None)
        if callable(metrics_fn):
            try:
                engine_metrics = metrics_fn()
            except Exception:  # noqa: BLE001
                engine_metrics = None
            if isinstance(engine_metrics, Mapping):
                extra["engine"] = dict(engine_metrics)
                if dtype_label is None and engine_metrics.get("dtype"):
                    dtype_label = str(engine_metrics["dtype"])
        metrics = process_metrics(
            stage="asr",
            device=str(device_for_metrics) if device_for_metrics is not None else None,
            dtype=dtype_label,
            load_s=load_s,
            infer_s=infer_s,
            total_s=total_s,
            chunk_count=len(results),
            extra=extra,
        )
        result = {
            "schema_version": 1,
            "stage": "asr",
            "component_id": component.get("id"),
            "adapter": component.get("adapter"),
            "chunks": results,
            "metrics": metrics,
        }
        if status_callback is not None:
            status_callback(
                {
                    "phase": "done",
                    "current": len(results),
                    "total": len(results),
                    "message": "识别完成",
                }
            )
        return result
    finally:
        if pcm is not None:
            close_memmap(pcm)


def main(argv: list[str] | None = None) -> int:
    return stage_cli_main("asr", execute_asr_stage, action="语音识别", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["execute_asr_stage", "main"]
