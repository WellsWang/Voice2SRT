"""Events sent from background workers to the Tkinter main thread.

Workers must never touch Tk widgets directly. They emit immutable dataclass
events through a ``queue.Queue`` and the UI pumps them with ``root.after``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _require_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _require_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True)
class StageEvent:
    """Pipeline stage changed, e.g. ``stage="asr"`` with human-readable text."""

    stage: str
    message: str = ""
    step: int | None = None
    total_steps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("StageEvent.stage must be a non-empty string")
        if (self.step is None) != (self.total_steps is None):
            raise ValueError("StageEvent.step and total_steps must be provided together")
        if self.step is not None and self.total_steps is not None:
            _require_positive_int("StageEvent.total_steps", self.total_steps)
            if not 0 <= self.step <= self.total_steps:
                raise ValueError("StageEvent.step must be within 0..total_steps")


@dataclass(frozen=True)
class ProgressEvent:
    """Generic unit-based progress for pipeline stages."""

    stage: str
    current: int
    total: int
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("ProgressEvent.stage must be a non-empty string")
        _require_non_negative_int("ProgressEvent.current", self.current)
        _require_positive_int("ProgressEvent.total", self.total)
        if self.current > self.total:
            raise ValueError("ProgressEvent.current must not exceed total")

    @property
    def percent(self) -> float:
        return self.current * 100.0 / self.total


@dataclass(frozen=True)
class DownloadProgressEvent:
    """Byte-level download progress for one model component and the whole job."""

    component_id: str
    component_index: int
    component_count: int
    bytes_downloaded: int
    bytes_total: int | None
    overall_bytes_downloaded: int
    overall_bytes_total: int | None
    speed_bps: float | None = None
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.component_id, str) or not self.component_id.strip():
            raise ValueError("DownloadProgressEvent.component_id must be non-empty")
        _require_positive_int("DownloadProgressEvent.component_count", self.component_count)
        if isinstance(self.component_index, bool) or not isinstance(self.component_index, int):
            raise ValueError("DownloadProgressEvent.component_index must be an integer")
        if not 1 <= self.component_index <= self.component_count:
            raise ValueError("component_index must be within 1..component_count")
        _require_non_negative_int("bytes_downloaded", self.bytes_downloaded)
        _require_non_negative_int("overall_bytes_downloaded", self.overall_bytes_downloaded)
        if self.bytes_total is not None:
            _require_non_negative_int("bytes_total", self.bytes_total)
            if self.bytes_downloaded > self.bytes_total:
                raise ValueError("bytes_downloaded must not exceed bytes_total")
        if self.overall_bytes_total is not None:
            _require_non_negative_int("overall_bytes_total", self.overall_bytes_total)
            if self.overall_bytes_downloaded > self.overall_bytes_total:
                raise ValueError("overall_bytes_downloaded must not exceed overall_bytes_total")
        if self.speed_bps is not None:
            if isinstance(self.speed_bps, bool) or not isinstance(self.speed_bps, (int, float)):
                raise ValueError("speed_bps must be numeric")
            if self.speed_bps < 0:
                raise ValueError("speed_bps must be non-negative")

    @property
    def component_percent(self) -> float | None:
        if self.bytes_total is None or self.bytes_total == 0:
            return None
        return self.bytes_downloaded * 100.0 / self.bytes_total

    @property
    def overall_percent(self) -> float | None:
        if self.overall_bytes_total is None or self.overall_bytes_total == 0:
            return None
        return self.overall_bytes_downloaded * 100.0 / self.overall_bytes_total


@dataclass(frozen=True)
class LogEvent:
    """One log line for the UI log panel."""

    message: str
    level: str = "INFO"

    def __post_init__(self) -> None:
        if not isinstance(self.message, str):
            raise TypeError("LogEvent.message must be a string")
        if self.level not in _LOG_LEVELS:
            raise ValueError(f"LogEvent.level must be one of {sorted(_LOG_LEVELS)}")


@dataclass(frozen=True)
class DoneEvent:
    """Background job completed successfully."""

    result: Any = None
    message: str = ""


@dataclass(frozen=True)
class ErrorEvent:
    """Background job failed; ``message`` is safe to show to the user."""

    message: str
    error_type: str = ""
    detail: str = ""


@dataclass(frozen=True)
class CancelledEvent:
    """Background job or download was cancelled by the user."""

    message: str = "已取消"
    stage: str = ""


WorkerEvent: TypeAlias = (
    StageEvent
    | ProgressEvent
    | DownloadProgressEvent
    | LogEvent
    | DoneEvent
    | ErrorEvent
    | CancelledEvent
)


__all__ = [
    "StageEvent",
    "ProgressEvent",
    "DownloadProgressEvent",
    "LogEvent",
    "DoneEvent",
    "ErrorEvent",
    "CancelledEvent",
    "WorkerEvent",
]
