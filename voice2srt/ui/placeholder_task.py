"""Placeholder processing job used in M3 until the real pipeline lands in M7.

It exercises the PROCESSING UI state, stage/progress events, cancellation and
the trigger-B "download then continue" flow without touching audio or models.
No SRT file is produced here.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from voice2srt.core.events import CancelledEvent, DoneEvent, ProgressEvent, StageEvent
from voice2srt.core.models import JobConfig

EventSink = Callable[[object], None]


def _pause(cancel_event: threading.Event | None, seconds: float) -> bool:
    """Sleep up to ``seconds``; return True if cancellation was requested."""
    if cancel_event is None:
        if seconds > 0:
            time.sleep(seconds)
        return False
    if seconds <= 0:
        return cancel_event.is_set()
    return cancel_event.wait(seconds)


def run_placeholder_processing(
    job: JobConfig,
    emit: EventSink,
    cancel_event: threading.Event | None = None,
    *,
    step_delay: float = 0.12,
    blocks: int = 5,
) -> None:
    """Emit deterministic events for a fake transcription job.

    Stages: prepare → asr (``blocks`` progress ticks) → align → write → done.
    Cancellation is checked between every stage/tick and emits
    :class:`CancelledEvent` instead of :class:`DoneEvent`.
    """
    if blocks <= 0:
        raise ValueError("blocks must be positive")

    emit(StageEvent(stage="prepare", message=f"准备处理音频：{job.audio_path.name}", step=1, total_steps=4))
    if _pause(cancel_event, step_delay):
        emit(CancelledEvent(stage="prepare"))
        return

    emit(
        StageEvent(
            stage="asr",
            message="正在模拟语音识别（真实识别流水线将在 M7 接入）",
            step=2,
            total_steps=4,
        )
    )
    for index in range(1, blocks + 1):
        if _pause(cancel_event, 0.0):
            emit(CancelledEvent(stage="asr"))
            return
        emit(
            ProgressEvent(
                stage="asr",
                current=index,
                total=blocks,
                message=f"模拟识别第 {index}/{blocks} 块",
            )
        )
        if _pause(cancel_event, step_delay):
            emit(CancelledEvent(stage="asr"))
            return

    emit(StageEvent(stage="align", message="正在模拟对齐时间轴", step=3, total_steps=4))
    if _pause(cancel_event, step_delay):
        emit(CancelledEvent(stage="align"))
        return

    emit(StageEvent(stage="write", message="正在模拟整理字幕", step=4, total_steps=4))
    if _pause(cancel_event, step_delay):
        emit(CancelledEvent(stage="write"))
        return
    emit(ProgressEvent(stage="write", current=1, total=1, message="模拟整理完成"))
    emit(DoneEvent(result=None, message="模拟处理完成（真实字幕生成将在 M7 接入）"))


__all__ = ["EventSink", "run_placeholder_processing"]
