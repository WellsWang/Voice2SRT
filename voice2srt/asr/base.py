"""Frozen ASR engine protocol.

Implementations (local now, online in a future release) receive one chunk of
16 kHz mono float32 PCM and return a :class:`RawTranscript`. Chunk planning,
timing and subtitle segmentation stay outside the engine.

The transcript is expected to cover the supplied chunk only. Engines must be
deterministic for a fixed audio chunk and model revision.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from voice2srt.core.models import RawTranscript


@runtime_checkable
class AsrEngine(Protocol):
    """Contract implemented by every local or online ASR adapter."""

    def name(self) -> str:
        """Human-readable engine identifier for logs and diagnostics."""
        ...

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> RawTranscript:
        """Transcribe one mono audio chunk.

        Args:
            audio: 1-D float32 waveform.
            sample_rate: Sample rate in Hz (currently always 16000).

        Returns:
            RawTranscript with raw text (punctuation allowed) and detected
            language string (may be empty if unknown).
        """
        ...


__all__ = ["AsrEngine"]
