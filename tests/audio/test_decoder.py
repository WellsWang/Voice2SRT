from __future__ import annotations

import io
import math
import threading
from pathlib import Path

import numpy as np
import pytest

import voice2srt.audio.decoder as decoder
from voice2srt.audio.decoder import (
    DecodedAudio,
    check_ffmpeg_available,
    classify_decode_failure,
    decode_audio,
    ffmpeg_executable,
    validate_audio_path,
)
from voice2srt.core.errors import DecodeError, InvalidAudioError, ProcessingCancelled
from tests.audio.helpers import encode_mp3, sine_samples, write_sine_wav, write_wav

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_MP3 = REPO_ROOT / "samples" / "sample.mp3"


@pytest.fixture(scope="module")
def ffmpeg() -> str:
    return ffmpeg_executable()


# ---------------------------------------------------------------------------
# FFmpeg location / validation
# ---------------------------------------------------------------------------


def test_ffmpeg_executable_and_startup_check(ffmpeg):
    assert Path(ffmpeg).is_file()
    assert check_ffmpeg_available() == ffmpeg


def test_ffmpeg_lookup_failure_is_decode_error(monkeypatch):
    import imageio_ffmpeg

    def boom():
        raise RuntimeError("no binary")

    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", boom)
    with pytest.raises(DecodeError, match="FFmpeg"):
        ffmpeg_executable()


def test_check_ffmpeg_nonzero_exit_is_decode_error(monkeypatch):
    class Result:
        returncode = 2

    monkeypatch.setattr(decoder.subprocess, "run", lambda *a, **k: Result())
    with pytest.raises(DecodeError, match="不可用"):
        check_ffmpeg_available()


def test_validate_audio_path_rejects_bad_inputs(tmp_path):
    with pytest.raises(InvalidAudioError, match="不支持"):
        validate_audio_path(tmp_path / "a.txt")
    with pytest.raises(InvalidAudioError, match="不存在"):
        validate_audio_path(tmp_path / "missing.mp3")
    directory = tmp_path / "folder.wav"
    directory.mkdir()
    with pytest.raises(InvalidAudioError, match="不是文件"):
        validate_audio_path(directory)
    wav = write_sine_wav(tmp_path / "ok.wav", 0.1)
    assert validate_audio_path(wav) == wav
    upper = tmp_path / "OK.MP3"
    upper.write_bytes(b"x")
    assert validate_audio_path(upper) == upper


# ---------------------------------------------------------------------------
# WAV / MP3 decoding and PCM access
# ---------------------------------------------------------------------------


def test_decode_wav_is_sample_exact_and_memmap_readonly(tmp_path):
    samples = sine_samples(1.25, frequency=330.0)  # 20000 samples
    wav = write_wav(tmp_path / "tone.wav", samples)
    workspace = tmp_path / "ws"

    decoded = decode_audio(wav, workspace)
    assert isinstance(decoded, DecodedAudio)
    assert decoded.pcm_path == workspace / "audio.f32"
    assert decoded.total_samples == 20000
    assert decoded.duration_s == pytest.approx(1.25)
    assert decoded.total_ms == 1250
    assert decoded.source_path == wav
    assert decoded.pcm_path.stat().st_size == 20000 * 4

    with decoded.open_pcm() as pcm:
        assert isinstance(pcm, np.memmap)
        assert pcm.dtype == np.dtype("<f4")
        assert pcm.shape == (20000,)
        assert pcm.flags.writeable is False
        expected = np.rint(samples * 32767.0) / 32767.0
        max_error = float(np.max(np.abs(np.asarray(pcm) - expected)))
        assert max_error < 1e-4
        # Duration corresponds exactly to sample count, not container metadata.
        assert len(pcm) == decoded.total_samples

    copied = decoded.read_slice(100, 300)
    assert copied.dtype == np.float32
    assert copied.shape == (200,)
    assert copied.flags.writeable is True
    assert float(np.max(np.abs(copied - samples[100:300]))) < 1e-3
    with pytest.raises(ValueError):
        decoded.read_slice(0, 20001)


def test_decode_resamples_stereo_44k_wav_to_16k_mono(tmp_path, ffmpeg):
    seconds = 1.0
    count = int(44100 * seconds)
    t = np.arange(count, dtype=np.float64) / 44100.0
    left = 0.2 * np.sin(2 * math.pi * 440.0 * t)
    right = 0.2 * np.sin(2 * math.pi * 440.0 * t)
    stereo = np.stack([left, right], axis=1)
    wav = write_wav(tmp_path / "stereo44k.wav", stereo, sample_rate=44100, channels=2)

    decoded = decode_audio(wav, tmp_path / "ws")
    assert abs(decoded.total_samples - 16000) <= 2
    assert decoded.sample_rate == 16000
    with decoded.open_pcm() as pcm:
        chunk = np.asarray(pcm[:16000], dtype=np.float64)
        assert np.max(np.abs(chunk)) > 0.1  # signal preserved, not silence
        # Dominant frequency is still ~440 Hz.
        spectrum = np.abs(np.fft.rfft(chunk))
        peak_hz = int(np.argmax(spectrum)) * 16000 / len(chunk)
        assert abs(peak_hz - 440.0) <= 5.0


def test_decode_test_mp3_matches_duration(tmp_path, ffmpeg):
    wav = write_sine_wav(tmp_path / "two.wav", 2.0, frequency=300.0)
    mp3 = encode_mp3(wav, tmp_path / "two.mp3", ffmpeg=ffmpeg)
    decoded = decode_audio(mp3, tmp_path / "ws")
    # MP3 framing/gapless metadata keeps this within a small tolerance.
    assert abs(decoded.total_samples - 32000) <= 2400
    assert decoded.total_ms == (decoded.total_samples * 1000 + 8000) // 16000
    with decoded.open_pcm() as pcm:
        assert len(pcm) == decoded.total_samples
        assert float(np.max(np.abs(np.asarray(pcm)))) > 0.1


def test_decode_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.mp3"
    empty.write_bytes(b"")
    with pytest.raises(DecodeError, match="为空"):
        decode_audio(empty, tmp_path / "ws")


def test_decode_rejects_corrupt_file_and_cleans_partial_pcm(tmp_path):
    fake = tmp_path / "fake.wav"
    fake.write_bytes(b"this is definitely not a wave file" * 10)
    workspace = tmp_path / "ws"
    with pytest.raises(DecodeError) as excinfo:
        decode_audio(fake, workspace)
    message = str(excinfo.value)
    assert "损坏" in message or "无法识别" in message or "解码失败" in message
    assert not (workspace / "audio.f32").exists()


def test_decode_reports_no_audio_stream(tmp_path, ffmpeg):
    # Content-first FFmpeg probing sees a video-only MP4 even with .mp3 suffix.
    video_mp4 = tmp_path / "video_only.mp4"
    import subprocess

    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=32x32:d=0.2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_mp4),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("ffmpeg lacks libx264 for generating a video-only fixture")
    disguised = tmp_path / "video_only.mp3"
    disguised.write_bytes(video_mp4.read_bytes())
    with pytest.raises(DecodeError, match="不包含音频流"):
        decode_audio(disguised, tmp_path / "ws")


def test_decode_missing_ffmpeg_executable_is_decode_error(tmp_path):
    wav = write_sine_wav(tmp_path / "tone.wav", 0.1)
    with pytest.raises(DecodeError, match="无法启动 FFmpeg"):
        decode_audio(wav, tmp_path / "ws", ffmpeg_path=str(tmp_path / "no-ffmpeg.exe"))


def test_classify_decode_failure_categories():
    assert "不包含音频流" in classify_decode_failure(
        "a.mp3", "Output file does not contain any stream"
    )
    assert "损坏或格式无法识别" in classify_decode_failure(
        "a.wav", "Invalid data found when processing input"
    )
    assert "音频解码失败" in classify_decode_failure("a.mp3", "something odd happened")
    long_stderr = "\n".join(f"line {i}" for i in range(10))
    message = classify_decode_failure("a.mp3", long_stderr)
    assert "line 9" in message and len(message) < 500


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_decode_cancel_before_start_does_not_decode(tmp_path):
    wav = write_sine_wav(tmp_path / "tone.wav", 0.5)
    cancel = threading.Event()
    cancel.set()
    workspace = tmp_path / "ws"
    with pytest.raises(ProcessingCancelled):
        decode_audio(wav, workspace, cancel_event=cancel)
    assert not (workspace / "audio.f32").exists()


def test_decode_cancel_during_decode_terminates_ffmpeg_and_cleans(tmp_path, monkeypatch):
    wav = write_sine_wav(tmp_path / "tone.wav", 0.5)
    cancel = threading.Event()
    events: dict[str, object] = {}

    class FakeProcess:
        def __init__(self, args, **kwargs):
            events["args"] = list(args)
            self.returncode = None
            self.stderr = io.BytesIO(b"")
            self.terminated = False
            self.killed = False
            # Simulate a partially written output file.
            Path(args[-1]).write_bytes(b"\x00\x00\x00\x00" * 10)
            events["process"] = self

        def poll(self):
            if not self.terminated:
                cancel.set()
                return None
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.killed = True
            self.returncode = -9

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(decoder.subprocess, "Popen", FakeProcess)
    workspace = tmp_path / "ws"
    with pytest.raises(ProcessingCancelled):
        decode_audio(wav, workspace, cancel_event=cancel)
    process = events["process"]
    assert process.terminated is True  # type: ignore[attr-defined]
    assert not (workspace / "audio.f32").exists()
    args = events["args"]
    assert "-nostdin" in args and "-vn" in args and "-f" in args and "f32le" in args
    assert str(wav) in args


# ---------------------------------------------------------------------------
# samples/sample.mp3 exit criterion (skipped when local sample is absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SAMPLE_MP3.is_file(), reason="local samples/sample.mp3 not present")
def test_decode_sample_mp3_full_length(tmp_path):
    decoded = decode_audio(SAMPLE_MP3, tmp_path / "ws")
    assert decoded.total_samples == 16_286_976  # M0 baseline @ 16 kHz
    assert decoded.total_ms == 1_017_936
    with decoded.open_pcm() as pcm:
        assert len(pcm) == 16_286_976
        assert pcm[0].dtype == np.float32
        assert np.isfinite(np.asarray(pcm[:16000], dtype=np.float64)).all()
