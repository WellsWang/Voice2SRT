from __future__ import annotations

import math
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from voice2srt.audio.vad import VAD_FRAME_SIZE, VadResult
from voice2srt.config import VadConfig

FULL_VAD_CONFIG = VadConfig(
    threshold=0.5,
    smoothing_window_frames=1,
    min_speech_ms=0,
    min_silence_ms=0,
)


def write_wav(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Write mono/stereo float samples in [-1, 1] as 16-bit PCM WAV."""
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim == 1:
        array = np.repeat(array[:, None], channels, axis=1)
    if array.ndim != 2 or array.shape[1] != channels:
        raise ValueError("samples shape does not match channels")
    pcm = np.clip(array, -1.0, 1.0)
    pcm = np.rint(pcm * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


def sine_samples(
    seconds: float,
    *,
    sample_rate: int = 16000,
    frequency: float = 220.0,
    amplitude: float = 0.25,
) -> np.ndarray:
    count = int(round(seconds * sample_rate))
    t = np.arange(count, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2.0 * math.pi * frequency * t)).astype(np.float32)


def write_sine_wav(
    path: Path,
    seconds: float,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    frequency: float = 220.0,
) -> Path:
    return write_wav(
        path,
        sine_samples(seconds, sample_rate=sample_rate, frequency=frequency),
        sample_rate=sample_rate,
        channels=channels,
    )


def encode_mp3(wav_path: Path, mp3_path: Path, *, ffmpeg: str) -> Path:
    """Encode a WAV to MP3 with the bundled FFmpeg (libmp3lame)."""
    import subprocess

    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(mp3_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return mp3_path


def vad_from_frame_flags(
    speech_frames: Sequence[bool],
    total_samples: int,
    *,
    high: float = 0.9,
    low: float = 0.1,
) -> VadResult:
    """Deterministic VadResult from exact per-frame speech flags."""
    expected = (total_samples + VAD_FRAME_SIZE - 1) // VAD_FRAME_SIZE
    flags = list(speech_frames)
    if len(flags) < expected:
        flags.extend([False] * (expected - len(flags)))
    flags = flags[:expected]
    probs = [high if flag else low for flag in flags]
    return VadResult.from_probs(probs, total_samples, FULL_VAD_CONFIG)


def make_vad_from_intervals(
    intervals: Sequence[tuple[int, int]],
    total_samples: int,
) -> VadResult:
    """Frame flags by frame midpoint membership in the given sample intervals."""
    frame_count = (total_samples + VAD_FRAME_SIZE - 1) // VAD_FRAME_SIZE
    flags: list[bool] = []
    for index in range(frame_count):
        start = index * VAD_FRAME_SIZE
        end = min(start + VAD_FRAME_SIZE, total_samples)
        midpoint = (start + end) / 2.0
        flags.append(any(start_i <= midpoint < end_i for start_i, end_i in intervals))
    return vad_from_frame_flags(flags, total_samples)
