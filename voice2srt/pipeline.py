"""End-to-end transcription pipeline (design 3, 6–10, M7).

Stages, all running in the worker thread (never touching Tk widgets):

    decode → VAD → chunk planning → ASR stage subprocess → exit →
    alignment stage subprocess → exit → pause classification → punctuation
    rebuild/filter → cue segmentation/wrapping → atomic SRT write

Progress is reported as weighted integer percentages (capped at 99 until the
DoneEvent, which the controller turns into 100 after a successful write).
Temporary PCM/request/result files live in a per-job workspace under the
application temp directory and are removed on success, cancellation or error.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from voice2srt.align.mapping import has_alignable_text
from voice2srt.audio.chunk_planner import AudioChunk, plan_chunks
from voice2srt.audio.decoder import DecodedAudio, decode_audio
from voice2srt.audio.vad import SileroVad, VadResult
from voice2srt.config import AppConfig, LayoutConfig, PauseConfig
from voice2srt.core.errors import (
    AlignmentError,
    GpuRuntimeError,
    ModelInferenceError,
    ModelLoadError,
    NoSpeechError,
    ProcessingCancelled,
)
from voice2srt.core.events import (
    DoneEvent,
    LogEvent,
    ProgressEvent,
    StageEvent,
)
from voice2srt.core.models import AlignedUnit, JobConfig
from voice2srt.gpu_runtime import configure_cuda_runtime
from voice2srt.models.manager import ModelManager
from voice2srt.paths import resolve_output_path
from voice2srt.subtitle.pauses import (
    PauseAnalysis,
    VAD_UNAVAILABLE_WARNING,
    classify_pauses,
)
from voice2srt.subtitle.segmenter import SegmentationResult, segment_cues
from voice2srt.subtitle.srt import SrtCue, SrtWriter, samples_to_ms
from voice2srt.tempfiles import workspace
from voice2srt.text.normalize import (
    normalize_transcript_text,
    prepare_alignment_text,
    remap_alignment_span,
)
from voice2srt.text.punctuation import rebuild_punctuation
from voice2srt.text.tokens import scan_text
from voice2srt.workers.contracts import (
    AlignChunkInput,
    AsrChunkInput,
    make_align_request,
    make_asr_request,
)
from voice2srt.workers.model_binding import BoundModel, bind_model
from voice2srt.workers.stage_runner import (
    AlignStageOutput,
    AsrStageOutput,
    StageRunner,
)

logger = logging.getLogger(__name__)

EventSink = Callable[[object], None]

# Progress weights (sum = 100). Progress events are capped at 99 before Done.
STAGE_WEIGHTS: tuple[tuple[str, int], ...] = (
    ("decode", 5),
    ("vad", 10),
    ("asr", 55),
    ("align", 20),
    ("text", 7),
    ("write", 3),
)
_STAGE_BASES: dict[str, tuple[int, int]] = {}
_cursor = 0
for _stage_name, _weight in STAGE_WEIGHTS:
    _STAGE_BASES[_stage_name] = (_cursor, _weight)
    _cursor += _weight
del _cursor, _stage_name, _weight

_MAX_PROGRESS_BEFORE_DONE = 99


class VadAnalyzer(Protocol):
    def analyze(
        self,
        pcm: object,
        *,
        total_samples: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VadResult: ...


class StageRunnerLike(Protocol):
    def run_asr(
        self,
        request: Mapping[str, Any],
        workspace: Path | str,
        *,
        cancel_event: Any = None,
        status_callback: Callable[[Mapping[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> AsrStageOutput: ...

    def run_align(
        self,
        request: Mapping[str, Any],
        workspace: Path | str,
        *,
        cancel_event: Any = None,
        status_callback: Callable[[Mapping[str, Any]], None] | None = None,
        timeout: float | None = None,
    ) -> AlignStageOutput: ...


@dataclass(frozen=True)
class PipelineResult:
    output_path: Path
    cue_count: int
    total_samples: int
    total_ms: int
    chunk_count: int
    keep_comma_period: bool
    vad_available: bool
    speech_segment_count: int
    language: str = ""
    asr_metrics: Mapping[str, Any] = field(default_factory=dict)
    align_metrics: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


class _WeightedProgress:
    def __init__(self, emit: EventSink) -> None:
        self._emit = emit
        self._stage = ""
        self._base = 0
        self._weight = 1
        self._last = -1
        self._message = ""

    def _send(self, percent: int, message: str) -> None:
        percent = max(self._last, min(_MAX_PROGRESS_BEFORE_DONE, percent))
        self._last = percent
        self._emit(
            ProgressEvent(
                stage=self._stage or "overall",
                current=percent,
                total=100,
                message=message,
            )
        )

    def begin(self, stage: str, message: str) -> None:
        base, weight = _STAGE_BASES[stage]
        self._stage = stage
        self._base = base
        self._weight = weight
        self._message = message
        self._emit(StageEvent(stage=stage, message=message))
        self._send(base, message)

    def update(self, fraction: float, message: str | None = None) -> None:
        clamped = max(0.0, min(1.0, float(fraction)))
        if message is not None:
            self._message = message
        percent = int(round(self._base + self._weight * clamped))
        self._send(percent, self._message)

    def complete(self, message: str | None = None) -> None:
        self.update(1.0, message)


def _emit_log(emit: EventSink, message: str, level: str = "INFO") -> None:
    emit(LogEvent(message=message, level=level))
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(message)


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingCancelled("已取消处理")


def _local_vad_segments(chunk: AudioChunk, vad: VadResult | None) -> tuple[tuple[int, int], ...]:
    if vad is None or not vad.available:
        return ()
    segments: list[tuple[int, int]] = []
    for segment in vad.speech_segments:
        start = max(segment.start_sample, chunk.start_sample)
        end = min(segment.end_sample, chunk.end_sample)
        if end > start:
            segments.append((start - chunk.start_sample, end - chunk.start_sample))
    return tuple(segments)


def _is_last_chunk_position(position: int, total: int) -> bool:
    return position == total - 1


def _unit_owned_by_chunk(unit: AlignedUnit, chunk: AudioChunk, *, is_last: bool) -> bool:
    midpoint2 = unit.start_sample + unit.end_sample
    if midpoint2 < chunk.owned_start_sample * 2:
        return False
    if is_last:
        return midpoint2 <= chunk.owned_end_sample * 2
    return midpoint2 < chunk.owned_end_sample * 2


def _needs_ascii_separator(previous_piece: str, next_piece: str) -> bool:
    if not previous_piece or not next_piece:
        return False
    left = previous_piece[-1]
    right = next_piece[0]
    if not (left.isascii() and right.isascii()):
        return False
    if left.isalnum() and (right.isalnum() or right in "\"'(["):
        return True
    if left in ".,;:!?" and (right.isalnum() or right in "\"'(["):
        return True
    return False


def _merge_chunks_to_transcript(
    chunks: list[AudioChunk],
    align_chunks_by_index: Mapping[int, Any],
    asr_chunks_by_index: Mapping[int, Any],
) -> tuple[str, tuple[AlignedUnit, ...]]:
    ordered = sorted(chunks, key=lambda item: item.index)
    total_chunks = len(ordered)
    global_parts: list[str] = []
    global_units: list[AlignedUnit] = []
    cursor = 0
    for position, chunk in enumerate(ordered):
        align_chunk = align_chunks_by_index.get(chunk.index)
        asr_chunk = asr_chunks_by_index.get(chunk.index)
        if align_chunk is None or asr_chunk is None:
            raise ModelInferenceError(f"阶段结果缺少分块 {chunk.index}")
        chunk_text = asr_chunk.text
        raw_units = list(align_chunk.units)
        if not raw_units:
            continue
        is_last = _is_last_chunk_position(position, total_chunks)
        kept_positions = [
            index
            for index, unit in enumerate(raw_units)
            if _unit_owned_by_chunk(unit, chunk, is_last=is_last)
        ]
        if not kept_positions:
            continue
        kept = [raw_units[index] for index in kept_positions]
        head_trimmed = kept_positions[0] > 0
        tail_trimmed = kept_positions[-1] < len(raw_units) - 1
        slice_start = kept[0].char_start if head_trimmed else 0
        slice_end = kept[-1].char_end if tail_trimmed else len(chunk_text)
        if slice_start < 0 or slice_end > len(chunk_text) or slice_end <= slice_start:
            raise AlignmentError(
                f"分块 {chunk.index} 对齐单元字符区间无效："
                f"[{slice_start}, {slice_end})，文本长度 {len(chunk_text)}"
            )
        piece = chunk_text[slice_start:slice_end]
        if not piece.strip() and not kept:
            continue
        if global_parts and _needs_ascii_separator(global_parts[-1], piece):
            global_parts.append(" ")
            cursor += 1
        piece_start = cursor
        global_parts.append(piece)
        cursor += len(piece)
        for unit in kept:
            char_start = piece_start + (unit.char_start - slice_start)
            char_end = piece_start + (unit.char_end - slice_start)
            if char_start < piece_start or char_end > cursor or char_end < char_start:
                raise AlignmentError(
                    f"分块 {chunk.index} 对齐单元映射到全局文本后区间无效："
                    f"[{char_start}, {char_end})"
                )
            global_units.append(
                AlignedUnit(
                    text=unit.text,
                    char_start=char_start,
                    char_end=char_end,
                    start_sample=unit.start_sample,
                    end_sample=unit.end_sample,
                    confidence=unit.confidence,
                )
            )
    text = "".join(global_parts)
    previous_end = 0
    previous_start = -1
    for index, unit in enumerate(global_units):
        if unit.start_sample < previous_start or unit.start_sample < previous_end:
            raise AlignmentError(
                f"合并分块对齐结果时出现时间倒退或重叠：第 {index} 个单元 "
                f"起点 {unit.start_sample}，前单元终点 {previous_end}"
            )
        if unit.char_start < 0 or unit.char_end > len(text) or unit.char_start < 0:
            raise AlignmentError(f"合并分块对齐结果时字符区间越界：第 {index} 个单元")
        previous_start = unit.start_sample
        previous_end = unit.end_sample
    return text, tuple(global_units)


class TranscriptionPipeline:
    """Orchestrates one complete audio → SRT job in the worker thread."""

    def __init__(
        self,
        manager: ModelManager,
        config: AppConfig | None = None,
        *,
        stage_runner: StageRunnerLike | None = None,
        vad_factory: Callable[[], VadAnalyzer] | None = None,
        decode_fn: Callable[..., DecodedAudio] | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self.manager = manager
        self.config = config if config is not None else AppConfig(paths=manager.paths)
        self._stage_runner: StageRunnerLike = stage_runner if stage_runner is not None else StageRunner()
        self._vad_factory: Callable[[], VadAnalyzer] = (
            vad_factory
            if vad_factory is not None
            else (lambda: SileroVad(config=self.config.vad))
        )
        self._decode_fn = decode_fn if decode_fn is not None else decode_audio
        self._logger = logger_ if logger_ is not None else logger

    def run(
        self,
        job: JobConfig,
        emit: EventSink,
        cancel_event: threading.Event | None = None,
    ) -> PipelineResult:
        """Run the whole pipeline; emits events and returns on success.

        ``DoneEvent`` is emitted after the SRT has been atomically written.
        Cancellation raises :class:`ProcessingCancelled`; expected failures
        raise their readable ``Voice2SRTError`` subclass after cleanup.
        """
        if not callable(emit):
            raise TypeError("emit 必须是可调用对象")
        started = time.perf_counter()
        bound: BoundModel = bind_model(self.manager, job.model_id)
        if bound.aligner is None:
            raise ModelLoadError(f"模型 {bound.display_name} 缺少对齐组件，无法生成字幕")
        runtime_status = configure_cuda_runtime(self.config.cuda_runtime_dir)
        if not runtime_status.ready:
            raise GpuRuntimeError(runtime_status.message)
        output_path = resolve_output_path(job.audio_path, job.output_dir)
        progress = _WeightedProgress(emit)
        warnings: list[str] = []

        with workspace(self.config.paths.temp_dir) as work:
            _check_cancel(cancel_event)

            # ---------------------------------------------------------- decode
            progress.begin("decode", f"正在解码音频：{job.audio_path.name}")
            decoded = self._decode_fn(job.audio_path, work, cancel_event=cancel_event)
            progress.complete(
                f"已解码音频：{job.audio_path.name}（{decoded.total_ms / 1000:.3f} 秒）"
            )
            _emit_log(
                emit,
                f"已解码 {job.audio_path.name}，时长 {decoded.total_ms / 1000:.3f} 秒"
                f"（{decoded.total_samples} 采样 @ 16 kHz）",
            )
            _check_cancel(cancel_event)

            # ------------------------------------------------------------- VAD
            progress.begin("vad", "正在分析语音活动（VAD）…")
            vad_result: VadResult | None = None
            chunks: list[AudioChunk] = []
            with decoded.open_pcm() as pcm:
                _check_cancel(cancel_event)
                try:
                    analyzer = self._vad_factory()
                    vad_result = analyzer.analyze(
                        pcm,
                        total_samples=decoded.total_samples,
                        cancel_event=cancel_event,
                    )
                except ProcessingCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - VAD failure must degrade
                    self._logger.warning("VAD 分析失败，将按时间间隙断句：%s", exc)
                    vad_result = VadResult.unavailable(decoded.total_samples, str(exc))
                if vad_result is None:
                    vad_result = VadResult.unavailable(decoded.total_samples, "VAD 返回空结果")
                if not vad_result.available:
                    message = VAD_UNAVAILABLE_WARNING
                    if vad_result.error:
                        message = f"{message}（{vad_result.error}）"
                    warnings.append(message)
                    _emit_log(emit, message, "WARNING")
                _check_cancel(cancel_event)
                chunks = plan_chunks(
                    decoded.total_samples,
                    vad_result,
                    pcm=pcm,
                    chunking=self.config.chunking,
                )
            speech_segments = len(vad_result.speech_segments) if vad_result.available else 0
            progress.complete(f"语音分析完成：{len(chunks)} 个分块")
            _emit_log(
                emit,
                f"VAD 完成：{speech_segments} 个语音段，规划 {len(chunks)} 个分块",
            )
            _check_cancel(cancel_event)

            # ------------------------------------------------------------- ASR
            progress.begin(
                "asr",
                f"正在加载识别模型并识别语音（{len(chunks)} 块）：{bound.display_name}",
            )
            asr_request = make_asr_request(
                decoded.pcm_path,
                component_id=bound.asr.id,
                adapter=bound.asr.adapter,
                model_dir=bound.asr.model_dir,
                chunks=[
                    AsrChunkInput(
                        index=chunk.index,
                        start_sample=chunk.start_sample,
                        end_sample=chunk.end_sample,
                    )
                    for chunk in chunks
                ],
            )

            def asr_status(status: Mapping[str, Any]) -> None:
                phase = str(status.get("phase") or "")
                current = int(status.get("current") or 0)
                total = int(status.get("total") or len(chunks)) or len(chunks)
                if phase == "loading":
                    progress.update(0.02, f"正在加载识别模型：{bound.display_name}…")
                elif phase == "done":
                    progress.update(1.0, f"识别完成：{len(chunks)} 个分块")
                elif phase == "running":
                    fraction = 0.10 + 0.85 * (current / total if total else 0.0)
                    if current <= 0:
                        message = f"正在识别语音（共 {total} 块）· 模型 {bound.display_name}"
                    else:
                        message = f"正在识别语音第 {current}/{total} 块 · 模型 {bound.display_name}"
                    progress.update(fraction, message)

            asr_output = self._stage_runner.run_asr(
                asr_request,
                work,
                cancel_event=cancel_event,
                status_callback=asr_status,
            )
            progress.complete(f"识别完成：{len(chunks)} 个分块")
            _emit_log(emit, f"识别完成：{len(chunks)} 个分块")
            _check_cancel(cancel_event)

            asr_by_index = {chunk.index: chunk for chunk in asr_output.chunks}
            for chunk in chunks:
                if chunk.index not in asr_by_index:
                    raise ModelInferenceError(f"识别阶段结果缺少分块 {chunk.index}")
            # Normalize transcript text before alignment so units/character
            # offsets refer to the same cleaned text that layout will render.
            normalized_asr: dict[int, Any] = {}
            for chunk in chunks:
                asr_chunk = asr_by_index[chunk.index]
                normalized_text = normalize_transcript_text(asr_chunk.text)
                if normalized_text != asr_chunk.text:
                    asr_chunk = replace(asr_chunk, text=normalized_text)
                normalized_asr[chunk.index] = asr_chunk
            asr_by_index = normalized_asr
            if not any(has_alignable_text(asr_by_index[chunk.index].text) for chunk in chunks):
                raise NoSpeechError("未检测到可识别的语音内容，未生成字幕文件")

            # ----------------------------------------------------------- align
            progress.begin(
                "align",
                f"正在强制对齐字幕时间轴（{len(chunks)} 块）…",
            )
            # Align a copy with protective spaces around punctuation next to
            # ASCII letters so Latin words are not merged across punctuation,
            # then remap unit character offsets back to the canonical text.
            align_text_by_index: dict[int, str] = {}
            align_map_by_index: dict[int, tuple[int | None, ...]] = {}
            align_inputs: list[AlignChunkInput] = []
            for chunk in chunks:
                asr_chunk = asr_by_index[chunk.index]
                align_text, align_map = prepare_alignment_text(asr_chunk.text)
                align_text_by_index[chunk.index] = align_text
                align_map_by_index[chunk.index] = align_map
                align_inputs.append(
                    AlignChunkInput(
                        index=chunk.index,
                        start_sample=chunk.start_sample,
                        end_sample=chunk.end_sample,
                        text=align_text,
                        language=asr_chunk.language,
                        vad_segments=_local_vad_segments(chunk, vad_result),
                    )
                )
            align_request = make_align_request(
                decoded.pcm_path,
                component_id=bound.aligner.id,
                adapter=bound.aligner.adapter,
                model_dir=bound.aligner.model_dir,
                chunks=align_inputs,
            )

            def align_status(status: Mapping[str, Any]) -> None:
                phase = str(status.get("phase") or "")
                current = int(status.get("current") or 0)
                total = int(status.get("total") or len(chunks)) or len(chunks)
                if phase == "loading":
                    progress.update(0.02, "正在加载对齐模型…")
                elif phase == "done":
                    progress.update(1.0, f"对齐完成：{len(chunks)} 个分块")
                elif phase == "running":
                    fraction = 0.10 + 0.85 * (current / total if total else 0.0)
                    if current <= 0:
                        message = f"正在对齐语音时间轴（共 {total} 块）"
                    else:
                        message = f"正在对齐第 {current}/{total} 块"
                    progress.update(fraction, message)

            align_output = self._stage_runner.run_align(
                align_request,
                work,
                cancel_event=cancel_event,
                status_callback=align_status,
            )
            progress.complete(f"对齐完成：{len(chunks)} 个分块")
            _emit_log(emit, f"对齐完成：{len(chunks)} 个分块")
            _check_cancel(cancel_event)

            raw_align_by_index = {chunk.index: chunk for chunk in align_output.chunks}
            for chunk in chunks:
                if chunk.index not in raw_align_by_index:
                    raise ModelInferenceError(f"对齐阶段结果缺少分块 {chunk.index}")
            align_by_index: dict[int, Any] = {}
            for chunk in chunks:
                align_chunk = raw_align_by_index[chunk.index]
                source_map = align_map_by_index[chunk.index]
                mapped_units: list[AlignedUnit] = []
                for unit in align_chunk.units:
                    remapped = remap_alignment_span(
                        source_map, unit.char_start, unit.char_end
                    )
                    if remapped is None:
                        raise AlignmentError(
                            f"分块 {chunk.index} 对齐单元映射到规范化文本后区间为空："
                            f"[{unit.char_start}, {unit.char_end})"
                        )
                    mapped_units.append(
                        replace(unit, char_start=remapped[0], char_end=remapped[1])
                    )
                align_by_index[chunk.index] = replace(
                    align_chunk, units=tuple(mapped_units)
                )
            global_text, global_units = _merge_chunks_to_transcript(
                chunks, align_by_index, asr_by_index
            )
            if not global_units or not has_alignable_text(global_text):
                raise NoSpeechError("未检测到可识别的语音内容，未生成字幕文件")
            languages = [
                asr_by_index[chunk.index].language
                for chunk in chunks
                if asr_by_index[chunk.index].language
            ]
            language = languages[0] if languages else ""

            # ------------------------------------------- text / cues / layout
            progress.begin("text", "正在断句、标点与排版…")
            _check_cancel(cancel_event)
            scanned = scan_text(global_text, global_units)
            pauses: PauseAnalysis = classify_pauses(
                global_units,
                global_text,
                vad_result,
                config=self.config.pause,
                protected_spans=scanned.protected_spans,
            )
            if pauses.warning and not any(pauses.warning in item for item in warnings):
                warnings.append(pauses.warning)
                _emit_log(emit, pauses.warning, "WARNING")
            transcript = rebuild_punctuation(
                scanned,
                pauses,
                keep_comma_period=job.keep_comma_period,
            )
            segmentation: SegmentationResult = segment_cues(
                transcript,
                self.config.layout,
                total_samples=decoded.total_samples,
            )
            for warning in segmentation.reading_speed_warnings:
                warnings.append(warning)
                _emit_log(emit, warning, "WARNING")
            if not segmentation.cues:
                raise NoSpeechError("未检测到可识别的语音内容，未生成字幕文件")
            progress.complete(f"排版完成：{len(segmentation.cues)} 条字幕")
            _emit_log(
                emit,
                f"断句排版完成：{len(segmentation.cues)} 条字幕，"
                f"{len(global_units)} 个对齐单元",
            )
            _check_cancel(cancel_event)

            # ----------------------------------------------------------- write
            progress.begin("write", f"正在写出字幕文件：{output_path.name}")
            _check_cancel(cancel_event)
            total_ms = max(1, samples_to_ms(decoded.total_samples))
            write_result = SrtWriter.write(
                segmentation.cues,
                output_path,
                total_ms,
                overwrite=True,
            )
            progress.complete("字幕文件已写出")
            elapsed = time.perf_counter() - started
            _emit_log(
                emit,
                f"已写出字幕：{write_result.path}（{write_result.cue_count} 条，"
                f"{write_result.bytes_written} 字节）",
            )
            _emit_log(emit, f"处理完成，用时 {elapsed:.2f} 秒")

            result = PipelineResult(
                output_path=write_result.path,
                cue_count=write_result.cue_count,
                total_samples=decoded.total_samples,
                total_ms=total_ms,
                chunk_count=len(chunks),
                keep_comma_period=job.keep_comma_period,
                vad_available=vad_result.available,
                speech_segment_count=speech_segments,
                language=language,
                asr_metrics=dict(asr_output.metrics),
                align_metrics=dict(align_output.metrics),
                warnings=tuple(warnings),
            )
            emit(
                DoneEvent(
                    result=result,
                    message=f"生成完成：{output_path.name}（{result.cue_count} 条字幕）",
                )
            )
            return result


__all__ = [
    "STAGE_WEIGHTS",
    "PipelineResult",
    "StageRunnerLike",
    "TranscriptionPipeline",
    "VadAnalyzer",
    "_merge_chunks_to_transcript",
]
