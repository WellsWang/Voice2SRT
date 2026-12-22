"""UI task state enumeration (shared by the future controller and UI)."""

from __future__ import annotations

from enum import StrEnum


class UiState(StrEnum):
    """Top-level activity state of the main window.

    ``DONE`` / ``FAILED`` are transient results that immediately return the UI
    to ``IDLE`` (see design 11.2), so they are not long-lived states.
    """

    IDLE = "idle"
    DOWNLOADING = "downloading"
    PROCESSING = "processing"

    @property
    def is_busy(self) -> bool:
        return self is not UiState.IDLE


__all__ = ["UiState"]
