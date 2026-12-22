"""Core data models shared across the pipeline.

This module is dependency-light on purpose: it only uses the standard library
(plus type annotations) so every layer can import these types without pulling
in PyTorch, Tkinter or audio libraries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class ComponentKind(StrEnum):
    """Kind of downloadable component referenced by a selectable model."""

    ASR = "asr"
    ALIGNER = "aligner"


@dataclass(frozen=True)
class SourceSpec:
    """Repository coordinates for one download source.

    ModelScope and Hugging Face use different commit hashes for the same
    component (confirmed during M0), so each source carries its own revision.
    """

    repo: str
    revision: str


@dataclass(frozen=True)
class ComponentSpec:
    """A downloadable model component declared in ``models.toml``.

    Validation of identifier syntax, source pairs and adapter availability is
    performed by the catalog loader (M2); this dataclass only carries data.
    """

    id: str
    kind: ComponentKind
    adapter: str
    version: str
    modelscope: SourceSpec | None = None
    huggingface: SourceSpec | None = None

    def sources(self) -> tuple[tuple[str, SourceSpec], ...]:
        """Return configured sources in canonical preference order."""
        result: list[tuple[str, SourceSpec]] = []
        if self.modelscope is not None:
            result.append(("modelscope", self.modelscope))
        if self.huggingface is not None:
            result.append(("huggingface", self.huggingface))
        return tuple(result)

    def has_any_source(self) -> bool:
        return self.modelscope is not None or self.huggingface is not None


@dataclass(frozen=True)
class ModelSpec:
    """One entry of the selectable model list."""

    id: str
    display_name: str
    components: tuple[str, ...]
    enabled: bool = True
    recommended: bool = False
    sort_order: int = 100

    def __post_init__(self) -> None:
        object.__setattr__(self, "components", tuple(self.components))


@dataclass(frozen=True)
class RawTranscript:
    """Raw ASR text for one chunk, before punctuation rewriting."""

    text: str
    language: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if not isinstance(self.language, str):
            raise TypeError("language must be a string")


@dataclass(frozen=True)
class AlignedUnit:
    """A word/character-level alignment unit on the global sample timeline.

    ``start_sample`` and ``end_sample`` are absolute sample indices at
    16 kHz. Zero-duration units (``start_sample == end_sample``) are allowed:
    the Qwen3 aligner produces them occasionally (M0 observed 3 of 127 units)
    and they are harmless for cue timing. Negative times and reversed ranges
    are rejected.
    """

    text: str
    char_start: int
    char_end: int
    start_sample: int
    end_sample: int
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("AlignedUnit.text must be a non-empty string")
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("invalid character range for AlignedUnit")
        if self.start_sample < 0:
            raise ValueError("AlignedUnit.start_sample must be non-negative")
        if self.end_sample < self.start_sample:
            raise ValueError("AlignedUnit.end_sample must be >= start_sample")
        if self.confidence is not None and not math.isfinite(self.confidence):
            raise ValueError("AlignedUnit.confidence must be finite when provided")

    @property
    def duration_samples(self) -> int:
        return self.end_sample - self.start_sample


@dataclass(frozen=True)
class JobConfig:
    """All user choices needed to run one subtitle generation job."""

    audio_path: Path
    output_dir: Path | None
    model_id: str
    keep_comma_period: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "audio_path", Path(self.audio_path))
        if self.output_dir is not None:
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("JobConfig.model_id must be a non-empty string")
        if not isinstance(self.keep_comma_period, bool):
            raise TypeError("JobConfig.keep_comma_period must be a bool")


__all__ = [
    "ComponentKind",
    "SourceSpec",
    "ComponentSpec",
    "ModelSpec",
    "RawTranscript",
    "AlignedUnit",
    "JobConfig",
]
