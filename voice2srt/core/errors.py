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


class NoSpeechError(Voice2SRTError):
    """No recognizable speech content was produced for the audio."""


class ModelNotFoundError(Voice2SRTError):
    """The requested enabled model is not present in the active catalog."""


class ModelDownloadError(Voice2SRTError):
    """A model component could not be downloaded or verified."""


class InsufficientDiskSpaceError(ModelDownloadError):
    """Not enough free disk space for the missing components plus reserve."""

    def __init__(self, required_bytes: int, free_bytes: int, path: Path | str) -> None:
        self.required_bytes = required_bytes
        self.free_bytes = free_bytes
        self.path = Path(path)
        super().__init__(
            f"磁盘空间不足：需要约 {required_bytes / 1024**2:.1f} MB"
            f"（含预留），可用约 {free_bytes / 1024**2:.1f} MB（{self.path}）"
        )


class DownloadCancelled(Voice2SRTError):
    """The user cancelled a model download."""


class ModelLoadError(Voice2SRTError):
    """A local model could not be loaded for inference."""


class GpuRuntimeError(Voice2SRTError):
    """The external GPU runtime (CUDA/cuDNN) is missing or incompatible."""


class ModelOutOfMemoryError(ModelLoadError):
    """Model loading/inference ran out of GPU or system memory."""


class ModelInferenceError(Voice2SRTError):
    """ASR or alignment inference failed for a reason other than OOM."""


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
    "NoSpeechError",
    "ModelNotFoundError",
    "ModelDownloadError",
    "InsufficientDiskSpaceError",
    "DownloadCancelled",
    "ModelLoadError",
    "GpuRuntimeError",
    "ModelOutOfMemoryError",
    "ModelInferenceError",
    "AlignmentError",
    "ProcessingCancelled",
    "SrtValidationError",
    "OutputPathError",
    "OutputExistsError",
    "OutputWriteError",
]
