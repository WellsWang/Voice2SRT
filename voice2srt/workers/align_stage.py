"""Alignment stage subprocess: load the local aligner, align all chunks, exit.

Runs in its own process after the ASR stage exits so it never shares a CUDA
context with the ASR model. Performs per-chunk validation and split recovery
and writes global-sample aligned units to the result JSON.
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

from voice2srt.align.mapping import choose_alignment_language, has_alignable_text  # noqa: E402
from voice2srt.align.recovery import align_with_recovery  # noqa: E402
from voice2srt.core.errors import AlignmentError, ProcessingCancelled  # noqa: E402
from voice2srt.models.adapters import create_aligner_adapter  # noqa: E402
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

AlignerFactory = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]


def _default_aligner_factory(component: Mapping[str, Any], options: Mapping[str, Any]) -> Any:
    return create_aligner_adapter(
        str(component["adapter"]),
        str(component["model_dir"]),
        device=options.get("device"),
    )


def _model_label(component: Mapping[str, Any]) -> str:
    model_dir = str(component.get("model_dir") or "")
    name = Path(model_dir).name if model_dir else ""
    return name or str(component.get("id") or "")


def _parse_vad_segments(chunk: Mapping[str, Any], length: int, chunk_index: int) -> list[tuple[int, int]]:
    raw = chunk.get("vad_segments") or []
    if not isinstance(raw, list):
        raise StageRequestError(f"分块 {chunk_index} 的 vad_segments 必须是数组")
    segments: list[tuple[int, int]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise StageRequestError(f"分块 {chunk_index} 的 vad_segments 条目必须是 [start, end]")
        start, end = item
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            raise StageRequestError(f"分块 {chunk_index} 的 vad_segments 必须是整数采样点")
        if start < 0 or end <= start or end > length:
            raise StageRequestError(f"分块 {chunk_index} 的 vad_segments 区间无效：[{start}, {end})")
        segments.append((start, end))
    return segments


def execute_align_stage(
    request: Mapping[str, Any],
    *,
    aligner_factory: AlignerFactory | None = None,
    status_callback: StatusCallback | None = None,
) -> dict[str, Any]:
    """Execute one alignment stage request and return the result JSON object."""
    total_started = time.perf_counter()
    pcm_path, component, options, raw_chunks = load_request(request, expected_stage="align")
    model_label = _model_label(component)
    factory = aligner_factory or _default_aligner_factory

    pcm = None
    try:
        pcm, total_samples = load_pcm_memmap(pcm_path)
        parsed: list[tuple[int, int, int, str, str, list[tuple[int, int]]]] = []
        seen_indexes: set[int] = set()
        for chunk in raw_chunks:
            index, start, end = parse_chunk_range(chunk, total_samples, require_text=True)
            if index in seen_indexes:
                raise StageRequestError(f"阶段请求包含重复的分块序号：{index}")
            seen_indexes.add(index)
            text = str(chunk.get("text", ""))
            language = str(chunk.get("language", "") or "")
            segments = _parse_vad_segments(chunk, end - start, index)
            parsed.append((index, start, end, text, language, segments))

        device_for_metrics = options.get("device")
        if status_callback is not None:
            status_callback(
                {"phase": "loading", "current": 0, "total": len(parsed), "message": f"正在加载对齐模型：{model_label}"}
            )

        try:
            aligner = factory(component, options)
        except Exception as exc:  # noqa: BLE001
            raise translate_inference_exception(exc, action="加载对齐模型", model_label=model_label) from exc

        load_started = time.perf_counter()
        load_fn = getattr(aligner, "load", None)
        if callable(load_fn):
            try:
                load_fn()
            except ProcessingCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                raise translate_inference_exception(exc, action="加载对齐模型", model_label=model_label) from exc
        engine_device = getattr(aligner, "device", None) or device_for_metrics
        if engine_device is not None:
            synchronize(str(engine_device))
        load_s = time.perf_counter() - load_started
        device_for_metrics = engine_device or device_for_metrics
        engine_dtype = getattr(aligner, "dtype", None)
        dtype_label = dtype_name(engine_dtype) if engine_dtype is not None else None

        if status_callback is not None:
            status_callback(
                {"phase": "running", "current": 0, "total": len(parsed), "message": "正在对齐分块"}
            )

        chunk_results: list[dict[str, Any]] = []
        infer_started = time.perf_counter()
        mode_counts: dict[str, int] = {}
        for position, (index, start, end, text, language, segments) in enumerate(parsed, start=1):
            audio = np.array(pcm[start:end], dtype=np.float32, copy=True)
            if not audio.flags.c_contiguous:
                audio = np.ascontiguousarray(audio)
            chunk_started = time.perf_counter()
            if not has_alignable_text(text):
                units_payload: list[dict[str, Any]] = []
                language_used = ""
                mode = "empty"
                attempts = 0
            else:
                try:
                    outcome = align_with_recovery(
                        aligner,
                        audio,
                        text,
                        language,
                        vad_segments=segments,
                        chunk_index=index,
                    )
                except ProcessingCancelled:
                    raise
                except AlignmentError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise translate_inference_exception(
                        exc, action="强制对齐", model_label=model_label
                    ) from exc
                language_used = choose_alignment_language(text, language)
                mode = outcome.mode
                attempts = outcome.attempts
                units_payload = []
                for unit in outcome.units:
                    global_start = start + unit.start_sample
                    global_end = start + unit.end_sample
                    if global_start < start or global_end > end:
                        raise AlignmentError(
                            f"分块 {index} 对齐单元超出分块全局范围：[{global_start}, {global_end})"
                        )
                    units_payload.append(
                        {
                            "text": unit.text,
                            "char_start": unit.char_start,
                            "char_end": unit.char_end,
                            "start_sample": global_start,
                            "end_sample": global_end,
                            "confidence": unit.confidence,
                        }
                    )
            if engine_device is not None:
                synchronize(str(engine_device))
            chunk_infer_s = time.perf_counter() - chunk_started
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            chunk_results.append(
                {
                    "index": index,
                    "start_sample": start,
                    "end_sample": end,
                    "language_used": language_used,
                    "units": units_payload,
                    "mode": mode,
                    "attempts": attempts,
                    "infer_s": round(chunk_infer_s, 3),
                }
            )
            if status_callback is not None:
                status_callback(
                    {
                        "phase": "running",
                        "current": position,
                        "total": len(parsed),
                        "message": f"已对齐第 {position}/{len(parsed)} 块",
                    }
                )
        infer_s = time.perf_counter() - infer_started
        total_s = time.perf_counter() - total_started

        extra: dict[str, Any] = {"recovery_modes": mode_counts}
        metrics_fn = getattr(aligner, "metrics", None)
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
            stage="align",
            device=str(device_for_metrics) if device_for_metrics is not None else None,
            dtype=dtype_label,
            load_s=load_s,
            infer_s=infer_s,
            total_s=total_s,
            chunk_count=len(chunk_results),
            extra=extra,
        )
        result = {
            "schema_version": 1,
            "stage": "align",
            "component_id": component.get("id"),
            "adapter": component.get("adapter"),
            "chunks": chunk_results,
            "metrics": metrics,
        }
        if status_callback is not None:
            status_callback(
                {
                    "phase": "done",
                    "current": len(chunk_results),
                    "total": len(chunk_results),
                    "message": "对齐完成",
                }
            )
        return result
    finally:
        if pcm is not None:
            close_memmap(pcm)


def main(argv: list[str] | None = None) -> int:
    return stage_cli_main("align", execute_align_stage, action="强制对齐", argv=argv)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["execute_align_stage", "main"]
