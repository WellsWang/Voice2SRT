"""FFmpeg decoding to a 16 kHz mono float32 temporary ``.f32`` file.

One decode per input file (no repeated ``-ss`` seek decoding): every chunk is
a slice of this single decoded stream so sample indices are globally exact.
FFmpeg is launched with an argument list, never through a shell.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voice2srt.config import SAMPLE_RATE
from voice2srt.core.errors import DecodeError, InvalidAudioError, ProcessingCancelled
from voice2srt.paths import is_supported_audio
from voice2srt.subtitle.srt import samples_to_ms

PCM_DTYPE = np.dtype("<f4")
PCM_FILENAME = "audio.f32"
_FFMPEG_POLL_SECONDS = 0.02
_TERMINATE_TIMEOUT_SECONDS = 2.0
_STDERR_LIMIT = 400

_NO_AUDIO_STREAM_MARKERS = (
    "does not contain any stream",
    "matches no streams",
    "no audio",
    "audio: none",
    "stream map",
)
_CORRUPT_MARKERS = (
    "invalid data found",
    "could not find codec parameters",
    "moov atom not found",
    "end of file",
    "error reading",
    "invalid argument",
    "no such file",
    "permission denied",
    "not a valid",
)


def ffmpeg_executable() -> str:
    """Locate the bundled FFmpeg executable shipped through ``imageio-ffmpeg``."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001 - import or binary lookup failure
        raise DecodeError(f"找不到可用的 FFmpeg：{exc}") from exc
    if not exe or not Path(exe).is_file():
        raise DecodeError(f"找不到可用的 FFmpeg 可执行文件：{exe!r}")
    return str(exe)


def check_ffmpeg_available() -> str:
    """Startup check: the bundled FFmpeg exists and answers ``-version``."""
    exe = ffmpeg_executable()
    try:
        result = subprocess.run(
            [exe, "-version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DecodeError(f"无法启动 FFmpeg：{exc}") from exc
    if result.returncode != 0:
        raise DecodeError(f"FFmpeg 不可用（退出码 {result.returncode}）")
    return exe


def validate_audio_path(path: Path | str) -> Path:
    """Validate that ``path`` is an existing MP3/WAV file; raise InvalidAudioError."""
    audio = Path(path)
    if not is_supported_audio(audio):
        raise InvalidAudioError(f"不支持的音频格式：{audio.suffix or '（无扩展名）'}；只支持 .mp3 和 .wav")
    if not audio.exists():
        raise InvalidAudioError(f"音频文件不存在：{audio}")
    if not audio.is_file():
        raise InvalidAudioError(f"音频路径不是文件：{audio}")
    return audio


@dataclass(frozen=True)
class DecodedAudio:
    """Handle to a decoded 16 kHz mono float32 PCM file.

    ``total_samples`` is the single source of truth for duration. The file is
    accessed read-only through ``numpy.memmap`` so long recordings do not have
    to fit in RAM.
    """

    pcm_path: Path
    total_samples: int
    sample_rate: int = SAMPLE_RATE
    source_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pcm_path", Path(self.pcm_path))
        if self.source_path is not None:
            object.__setattr__(self, "source_path", Path(self.source_path))
        if isinstance(self.total_samples, bool) or not isinstance(self.total_samples, int):
            raise TypeError("total_samples must be an integer")
        if self.total_samples <= 0:
            raise ValueError("total_samples must be positive")
        if self.sample_rate != SAMPLE_RATE:
            raise ValueError(f"sample_rate must be {SAMPLE_RATE}")

    @property
    def duration_s(self) -> float:
        return self.total_samples / self.sample_rate

    @property
    def total_ms(self) -> int:
        return samples_to_ms(self.total_samples)

    def open_memmap(self) -> np.memmap:
        """Open the PCM file read-only as a 1-D float32 memmap."""
        return np.memmap(
            self.pcm_path,
            dtype=PCM_DTYPE,
            mode="r",
            shape=(self.total_samples,),
        )

    @contextmanager
    def open_pcm(self) -> Iterator[np.memmap]:
        """Context manager that closes the underlying mapping on exit."""
        array = self.open_memmap()
        try:
            yield array
        finally:
            mm = getattr(array, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except (BufferError, OSError):
                    pass

    def read_slice(self, start_sample: int = 0, end_sample: int | None = None) -> np.ndarray:
        """Return a copied float32 slice (convenience for small windows/tests)."""
        end = self.total_samples if end_sample is None else end_sample
        if start_sample < 0 or end < start_sample or end > self.total_samples:
            raise ValueError("invalid sample slice range")
        with self.open_pcm() as pcm:
            return np.array(pcm[start_sample:end], dtype=np.float32, copy=True)


def _summarize_stderr(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return ""
    summary = " | ".join(lines[-2:])
    if len(summary) > _STDERR_LIMIT:
        summary = summary[: _STDERR_LIMIT - 1] + "…"
    return summary


def classify_decode_failure(audio_path: Path | str, stderr: str) -> str:
    """Turn FFmpeg stderr into a readable Chinese decode error message."""
    name = Path(audio_path).name
    lowered = stderr.lower()
    summary = _summarize_stderr(stderr)
    if any(marker in lowered for marker in _NO_AUDIO_STREAM_MARKERS):
        base = f"音频文件不包含音频流：{name}"
    elif any(marker in lowered for marker in _CORRUPT_MARKERS):
        base = f"音频文件损坏或格式无法识别：{name}"
    else:
        base = f"音频解码失败：{name}"
    return f"{base}（{summary}）" if summary else base


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    try:
        process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=_TERMINATE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=_TERMINATE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            pass


def _run_ffmpeg(
    args: list[str],
    *,
    cancel_event: threading.Event | None,
) -> tuple[int, str]:
    """Run FFmpeg with no shell and optionally poll for cancellation."""
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        process = subprocess.Popen(  # noqa: S603 - fixed executable + argument list, no shell
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
    except OSError as exc:
        raise DecodeError(f"无法启动 FFmpeg：{exc}") from exc

    if cancel_event is None:
        try:
            _stdout, stderr_bytes = process.communicate()
        except Exception:
            _terminate_process(process)
            raise
        return process.returncode, (stderr_bytes or b"").decode("utf-8", errors="replace")

    # Cancellable polling path (short sleeps; no Tk calls from the worker thread).
    try:
        while process.poll() is None:
            if cancel_event.is_set():
                _terminate_process(process)
                raise ProcessingCancelled("已取消音频解码")
            time.sleep(_FFMPEG_POLL_SECONDS)
        stderr_bytes = process.stderr.read() if process.stderr is not None else b""
        return process.returncode, (stderr_bytes or b"").decode("utf-8", errors="replace")
    except BaseException:
        if process.poll() is None:
            _terminate_process(process)
        raise
    finally:
        if process.stderr is not None:
            try:
                process.stderr.close()
            except OSError:
                pass


def decode_audio(
    audio_path: Path | str,
    workspace_dir: Path | str,
    *,
    ffmpeg_path: str | None = None,
    cancel_event: threading.Event | None = None,
) -> DecodedAudio:
    """Decode ``audio_path`` to ``workspace_dir/audio.f32`` (16 kHz mono float32).

    Raises:
        InvalidAudioError: unsupported extension or missing/unreadable file.
        DecodeError: empty/corrupt input, no audio stream, no decoded samples or
            FFmpeg unavailable.
        ProcessingCancelled: ``cancel_event`` was set while decoding.
    """
    audio = validate_audio_path(audio_path)
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingCancelled("已取消音频解码")

    try:
        source_size = audio.stat().st_size
    except OSError as exc:
        raise InvalidAudioError(f"音频文件无法读取：{audio}（{exc}）") from exc
    if source_size == 0:
        raise DecodeError(f"音频文件为空：{audio.name}")

    workspace = Path(workspace_dir)
    try:
        workspace.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DecodeError(f"无法创建临时解码目录 {workspace}：{exc}") from exc
    pcm_path = workspace / PCM_FILENAME
    _remove_quietly(pcm_path)

    exe = ffmpeg_path if ffmpeg_path is not None else ffmpeg_executable()
    args = [
        exe,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(audio),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        str(pcm_path),
    ]

    try:
        returncode, stderr = _run_ffmpeg(args, cancel_event=cancel_event)
    except ProcessingCancelled:
        _remove_quietly(pcm_path)
        raise
    except DecodeError:
        _remove_quietly(pcm_path)
        raise
    except OSError as exc:
        _remove_quietly(pcm_path)
        raise DecodeError(f"音频解码失败：{audio.name}（{exc}）") from exc

    if returncode != 0:
        _remove_quietly(pcm_path)
        raise DecodeError(classify_decode_failure(audio, stderr))
    if cancel_event is not None and cancel_event.is_set():
        _remove_quietly(pcm_path)
        raise ProcessingCancelled("已取消音频解码")

    try:
        size = pcm_path.stat().st_size
    except OSError:
        size = 0
    total_samples = size // PCM_DTYPE.itemsize
    if total_samples <= 0:
        _remove_quietly(pcm_path)
        detail = _summarize_stderr(stderr)
        suffix = f"（{detail}）" if detail else ""
        raise DecodeError(f"音频文件不包含可解码的音频数据：{audio.name}{suffix}")

    # FFmpeg writes whole float32 samples; guard against a truncated trailing byte.
    expected_size = total_samples * PCM_DTYPE.itemsize
    if size != expected_size:
        try:
            with open(pcm_path, "r+b") as handle:
                handle.truncate(expected_size)
        except OSError as exc:
            _remove_quietly(pcm_path)
            raise DecodeError(f"解码结果不完整：{audio.name}（{exc}）") from exc

    return DecodedAudio(
        pcm_path=pcm_path,
        total_samples=total_samples,
        sample_rate=SAMPLE_RATE,
        source_path=audio,
    )


__all__ = [
    "PCM_DTYPE",
    "PCM_FILENAME",
    "DecodedAudio",
    "check_ffmpeg_available",
    "classify_decode_failure",
    "decode_audio",
    "ffmpeg_executable",
    "validate_audio_path",
]
