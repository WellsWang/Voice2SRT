"""Frozen forced-aligner protocol.

An aligner receives the same chunk audio that was transcribed and the raw
transcript for that chunk. It returns word/character units whose sample
timestamps are local to the supplied chunk; the pipeline adds the chunk's
absolute sample offset and validates coverage/ordering.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from voice2srt.core.models import AlignedUnit


@runtime_checkable
class ForcedAligner(Protocol):
    """Contract implemented by every local alignment adapter."""

    def align(self, audio: np.ndarray, text: str, language: str) -> list[AlignedUnit]:
        """Align ``text`` to one mono chunk audio.

        Args:
            audio: 1-D float32 waveform of the chunk.
            text: Raw transcript text for the chunk (may contain punctuation).
            language: Alignment language hint, e.g. ``"Chinese"``.

        Returns:
            Alignment units in reading order. ``start_sample`` and
            ``end_sample`` are chunk-local sample indices (zero-duration units
            are allowed; negative or reversed ranges are not).
        """
        ...


__all__ = ["ForcedAligner"]
