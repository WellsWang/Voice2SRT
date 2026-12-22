"""Exception hierarchy shared by the core, workers and UI layers.

All expected failures derive from :class:`Voice2SRTError` so the UI can turn
them into readable messages without catching arbitrary exceptions. Error
messages are user-facing Chinese text; technical details belong in logs.
"""

from __future__ import annotations

from pathlib import Path


class Voice2SRTError(Exception):
    """Base class for all expected Voice2SRT failures."""


class ConfigError(Voice2SRTError):
    """Invalid or unreadable application configuration."""


class ModelCatalogError(ConfigError):
    """Invalid or unreadable model catalog (``models.toml``)."""


class InvalidAudioError(Voice2SRTError):
    """The selected audio file is missing or not a supported MP3/WAV."""


class DecodeError(Voice2SRTError):
    """FFmpeg failed to decode the audio into PCM."""


class ModelDownloadError(Voice2SRTError):
    """A model component could not be downloaded or verified."""


class DownloadCancelled(Voice2SRTError):
    """The user cancelled a model download."""


class ModelLoadError(Voice2SRTError):
    """A local model could not be loaded for inference."""


class ModelOutOfMemoryError(ModelLoadError):
    """Model loading/inference ran out of GPU or system memory."""


class AlignmentError(Voice2SRTError):
    """Forced alignment failed validation even after recovery attempts."""


class ProcessingCancelled(Voice2SRTError):
    """The user cancelled an audio processing job."""


class SrtValidationError(Voice2SRTError):
    """Subtitle cues violate SRT invariants and must not be written."""


class OutputPathError(Voice2SRTError):
    """The output target path is invalid or cannot be prepared."""


class OutputExistsError(OutputPathError):
    """The output file already exists and overwrite was not authorized."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        super().__init__(f"目标文件已存在：{self.path}")


class OutputWriteError(OutputPathError):
    """Writing the SRT file failed; any existing target is left untouched."""

    def __init__(self, path: Path | str, message: str = "") -> None:
        self.path = Path(path)
        detail = f"：{message}" if message else ""
        super().__init__(f"无法写入文件 {self.path}{detail}")


__all__ = [
    "Voice2SRTError",
    "ConfigError",
    "ModelCatalogError",
    "InvalidAudioError",
    "DecodeError",
    "ModelDownloadError",
    "DownloadCancelled",
    "ModelLoadError",
    "ModelOutOfMemoryError",
    "AlignmentError",
    "ProcessingCancelled",
    "SrtValidationError",
    "OutputPathError",
    "OutputExistsError",
    "OutputWriteError",
]
