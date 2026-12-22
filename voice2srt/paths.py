"""Audio/output path helpers (no Tkinter dependency).

Overwrite confirmation is expressed as a callback so the UI can supply a
message box while the core remains testable headlessly.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from voice2srt.core.errors import OutputExistsError, OutputPathError

SUPPORTED_AUDIO_EXTENSIONS = frozenset({".mp3", ".wav"})
SRT_SUFFIX = ".srt"

OverwriteConfirmer = Callable[[Path], bool]


def is_supported_audio(path: Path | str) -> bool:
    """Return True when the path has an accepted MP3/WAV extension (case-insensitive)."""
    return Path(path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def resolve_output_path(audio_path: Path | str, output_dir: Path | str | None = None) -> Path:
    """Resolve the SRT path for ``audio_path``.

    With no ``output_dir`` the subtitle is written next to the audio file with
    the same stem (``meeting.v2.final.mp3`` -> ``meeting.v2.final.srt``).
    """
    audio = Path(audio_path)
    base_dir = Path(output_dir) if output_dir is not None else audio.parent
    return base_dir / f"{audio.stem}{SRT_SUFFIX}"


def prepare_output_target(
    audio_path: Path | str,
    output_dir: Path | str | None = None,
    *,
    confirm_overwrite: OverwriteConfirmer | None = None,
    create_dir: bool = True,
) -> Path | None:
    """Resolve and prepare the output target before expensive work starts.

    - If the target exists, ``confirm_overwrite(path)`` is called. A falsy
      result returns ``None`` (job should abort without touching the file).
      Without a callback an :class:`OutputExistsError` is raised instead of
      silently overwriting.
    - Existing targets that are directories raise :class:`OutputPathError`.
    - The parent directory is created when ``create_dir`` is True.

    Returns the target path, or ``None`` if the user declined overwrite.
    """
    target = resolve_output_path(audio_path, output_dir)

    if target.exists():
        if not target.is_file():
            raise OutputPathError(f"输出路径已存在但不是文件：{target}")
        if confirm_overwrite is None:
            raise OutputExistsError(target)
        if not confirm_overwrite(target):
            return None

    parent = target.parent
    if create_dir:
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OutputPathError(f"无法创建输出目录 {parent}：{exc}") from exc
    if not parent.is_dir():
        raise OutputPathError(f"输出目录不存在或不是目录：{parent}")

    return target


__all__ = [
    "SUPPORTED_AUDIO_EXTENSIONS",
    "SRT_SUFFIX",
    "OverwriteConfirmer",
    "is_supported_audio",
    "resolve_output_path",
    "prepare_output_target",
]
