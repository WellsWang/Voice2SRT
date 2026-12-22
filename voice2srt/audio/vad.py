"""Frame-level Silero VAD (ONNX Runtime, 16 kHz mono).

The model is bundled at ``resources/vad/silero_vad.onnx`` (see the README in
that directory for provenance). Audio is evaluated in 512-sample frames
(32 ms); the model receives a 64-sample left context prepended to each frame
and carries an internal ``state`` tensor between frames, matching the official
Silero v5+ ONNX wrapper.

Failure policy (design 7.2): initialization or inference problems never crash
the pipeline. They are logged as a warning and returned as an unavailable
:class:`VadResult`, so later stages fall back to time-gap-only decisions.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voice2srt.config import SAMPLE_RATE, VadConfig
from voice2srt.core.errors import ProcessingCancelled

VAD_FRAME_SIZE = 512
VAD_CONTEXT_SIZE = 64
VAD_STATE_SHAPE = (2, 1, 128)
VAD_MODEL_RELATIVE = Path("resources") / "vad" / "silero_vad.onnx"

logger = logging.getLogger(__name__)


class VadModelNotFoundError(FileNotFoundError):
    """The bundled Silero VAD ONNX model file could not be located."""


def bundled_vad_model_path() -> Path:
    """Locate the read-only Silero VAD model shipped with the application."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / VAD_MODEL_RELATIVE)
    candidates.append(Path(__file__).resolve().parents[2] / VAD_MODEL_RELATIVE)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise VadModelNotFoundError(f"找不到内置 Silero VAD 模型：{searched}")


@dataclass(frozen=True)
class SpeechSegment:
    """Half-open speech interval ``[start_sample, end_sample)`` in global samples."""

    start_sample: int
    end_sample: int

    def __post_init__(self) -> None:
        if isinstance(self.start_sample, bool) or not isinstance(self.start_sample, int):
            raise TypeError("SpeechSegment.start_sample 必须是整数")
        if isinstance(self.end_sample, bool) or not isinstance(self.end_sample, int):
            raise TypeError("SpeechSegment.end_sample 必须是整数")
        if self.start_sample < 0:
            raise ValueError("SpeechSegment.start_sample 不能为负")
        if self.end_sample <= self.start_sample:
            raise ValueError("SpeechSegment.end_sample 必须大于 start_sample")

    @property
    def length_samples(self) -> int:
        return self.end_sample - self.start_sample


def _ms_to_frames(ms: int, frame_size: int, sample_rate: int) -> int:
    if ms <= 0:
        return 0
    return int(math.ceil(ms * sample_rate / (1000.0 * frame_size)))


def smooth_probabilities(probabilities: Sequence[float], window: int) -> tuple[float, ...]:
    """Centered moving average with a shrinking window at the audio edges."""
    values: list[float] = []
    for value in probabilities:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("VAD 帧概率必须是有限数字")
        values.append(min(1.0, max(0.0, number)))
    if window <= 1 or not values:
        return tuple(values)
    left = (window - 1) // 2
    right = window - 1 - left
    count = len(values)
    smoothed: list[float] = []
    for index in range(count):
        start = max(0, index - left)
        end = min(count, index + right + 1)
        window_values = values[start:end]
        smoothed.append(sum(window_values) / len(window_values))
    return tuple(smoothed)


def segments_from_speech_mask(
    speech_mask: Sequence[bool],
    *,
    frame_size: int,
    total_samples: int,
    min_speech_frames: int,
    min_silence_frames: int,
) -> tuple[SpeechSegment, ...]:
    """Convert a frame-level speech mask into sample-level speech segments.

    Speech runs separated by fewer than ``min_silence_frames`` silent frames
    are merged; runs shorter than ``min_speech_frames`` are discarded.
    """
    if total_samples <= 0 or frame_size <= 0:
        return ()
    raw_runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_speech in enumerate(speech_mask):
        if is_speech and start is None:
            start = index
        elif not is_speech and start is not None:
            raw_runs.append((start, index))
            start = None
    if start is not None:
        raw_runs.append((start, len(speech_mask)))

    merged: list[tuple[int, int]] = []
    for run_start, run_end in raw_runs:
        if merged and (run_start - merged[-1][1]) < min_silence_frames:
            merged[-1] = (merged[-1][0], run_end)
        else:
            merged.append((run_start, run_end))

    segments: list[SpeechSegment] = []
    for run_start, run_end in merged:
        if (run_end - run_start) < min_speech_frames:
            continue
        seg_start = min(run_start * frame_size, total_samples)
        seg_end = min(run_end * frame_size, total_samples)
        if seg_end > seg_start:
            segments.append(SpeechSegment(seg_start, seg_end))
    return tuple(segments)


@dataclass(frozen=True)
class VadResult:
    """Frame probabilities, silence mask and speech segments for one PCM stream.

    ``frame_probs`` are raw model outputs, ``smoothed_probs`` the short-window
    smoothed values used for ``silence_mask`` (``True`` when smoothed
    probability is below the threshold). Unavailable results carry an empty
    mask and ``available=False``; callers must degrade rather than fail.
    """

    available: bool
    total_samples: int
    frame_probs: tuple[float, ...] = ()
    smoothed_probs: tuple[float, ...] = ()
    silence_mask: tuple[bool, ...] = ()
    speech_segments: tuple[SpeechSegment, ...] = ()
    frame_size: int = VAD_FRAME_SIZE
    sample_rate: int = SAMPLE_RATE
    threshold: float = 0.5
    error: str | None = None

    def __post_init__(self) -> None:
        if self.total_samples < 0:
            raise ValueError("VadResult.total_samples 不能为负")
        if self.frame_size <= 0:
            raise ValueError("VadResult.frame_size 必须为正")
        if self.available:
            count = len(self.smoothed_probs)
            if len(self.frame_probs) != count or len(self.silence_mask) != count:
                raise ValueError("VadResult 帧概率与静音掩码长度不一致")
        elif self.frame_probs or self.smoothed_probs or self.silence_mask or self.speech_segments:
            raise ValueError("不可用的 VadResult 不能携带帧数据")

    @property
    def frame_count(self) -> int:
        return len(self.smoothed_probs)

    @property
    def duration_samples(self) -> int:
        return self.total_samples

    @classmethod
    def from_probs(
        cls,
        frame_probs: Sequence[float],
        total_samples: int,
        config: VadConfig | None = None,
        *,
        frame_size: int = VAD_FRAME_SIZE,
    ) -> "VadResult":
        cfg = config if config is not None else VadConfig()
        if isinstance(total_samples, bool) or not isinstance(total_samples, int):
            raise TypeError("total_samples 必须是整数")
        if total_samples < 0:
            raise ValueError("total_samples 不能为负")
        if frame_size != VAD_FRAME_SIZE:
            raise ValueError(f"Silero VAD 在 16 kHz 下只支持 {VAD_FRAME_SIZE} 采样的帧")
        expected = (total_samples + frame_size - 1) // frame_size if total_samples > 0 else 0
        if len(frame_probs) != expected:
            raise ValueError(
                f"VAD 帧概率数量不匹配：期望 {expected} 帧，实际 {len(frame_probs)} 帧"
            )
        checked: list[float] = []
        for value in frame_probs:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("VAD 帧概率必须是有限数字")
            checked.append(min(1.0, max(0.0, number)))
        raw = tuple(checked)
        smoothed = smooth_probabilities(raw, cfg.smoothing_window_frames)
        silence_mask = tuple(value < float(cfg.threshold) for value in smoothed)
        speech_mask = tuple(not silent for silent in silence_mask)
        min_speech_frames = _ms_to_frames(cfg.min_speech_ms, frame_size, SAMPLE_RATE)
        min_silence_frames = _ms_to_frames(cfg.min_silence_ms, frame_size, SAMPLE_RATE)
        segments = segments_from_speech_mask(
            speech_mask,
            frame_size=frame_size,
            total_samples=total_samples,
            min_speech_frames=min_speech_frames,
            min_silence_frames=min_silence_frames,
        )
        return cls(
            available=True,
            total_samples=total_samples,
            frame_probs=raw,
            smoothed_probs=smoothed,
            silence_mask=silence_mask,
            speech_segments=segments,
            frame_size=frame_size,
            sample_rate=SAMPLE_RATE,
            threshold=float(cfg.threshold),
        )

    @classmethod
    def unavailable(
        cls,
        total_samples: int,
        error: str | None = None,
        *,
        frame_size: int = VAD_FRAME_SIZE,
    ) -> "VadResult":
        return cls(
            available=False,
            total_samples=max(0, int(total_samples)),
            frame_size=frame_size,
            error=error or "VAD 不可用",
        )

    def silence_ratio(self, start_sample: int, end_sample: int) -> float:
        """Fraction of silent frames overlapping ``[start_sample, end_sample)``.

        The interval must lie within the decoded stream. An empty interval
        returns ``0.0``; an interval shorter than one frame is approximated
        using that frame's silence probability (``1 - smoothed_probability``).
        """
        if (
            isinstance(start_sample, bool)
            or isinstance(end_sample, bool)
            or not isinstance(start_sample, int)
            or not isinstance(end_sample, int)
        ):
            raise TypeError("silence_ratio 的起止采样点必须是整数")
        if start_sample < 0 or end_sample < start_sample or end_sample > self.total_samples:
            raise ValueError("silence_ratio 区间超出音频范围")
        if not self.available or self.frame_count == 0:
            return 0.0
        if end_sample == start_sample:
            return 0.0
        if end_sample - start_sample < self.frame_size:
            frame_index = min(start_sample // self.frame_size, self.frame_count - 1)
            return min(1.0, max(0.0, 1.0 - self.smoothed_probs[frame_index]))
        first_frame = start_sample // self.frame_size
        last_frame = min((end_sample - 1) // self.frame_size, self.frame_count - 1)
        if last_frame < first_frame:
            return 0.0
        window = self.silence_mask[first_frame : last_frame + 1]
        silent = sum(1 for is_silent in window if is_silent)
        return silent / len(window)


class SileroVad:
    """Thin ONNX Runtime wrapper producing a :class:`VadResult` per PCM array.

    Initialization failures (missing/corrupt model, missing ONNX Runtime) are
    captured and reported through :attr:`available` / :attr:`init_error`.
    Use :meth:`analyze` to run frame inference; it never raises for model or
    inference failures, returning an unavailable result instead.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        config: VadConfig | None = None,
        logger: logging.Logger | None = None,
        session: object | None = None,
    ) -> None:
        self.config = config if config is not None else VadConfig()
        self._logger = logger if logger is not None else logging.getLogger(__name__)
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self._session: object | None = None
        self._init_error: str | None = None
        if session is not None:
            self._session = session
            return
        try:
            if self.model_path is None:
                self.model_path = bundled_vad_model_path()
            self._load()
        except Exception as exc:  # noqa: BLE001 - any init failure degrades VAD
            self._session = None
            self._init_error = f"{type(exc).__name__}: {exc}"
            self._logger.warning("VAD 不可用，将按时间间隙断句：%s", exc)

    def _load(self) -> None:
        import onnxruntime

        assert self.model_path is not None
        if not self.model_path.is_file():
            raise VadModelNotFoundError(f"Silero VAD 模型文件不存在：{self.model_path}")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    @property
    def available(self) -> bool:
        return self._session is not None and self._init_error is None

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def analyze(
        self,
        pcm: object,
        *,
        total_samples: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> VadResult:
        """Run frame-level VAD on a 1-D float32 PCM array/memmap.

        Note: this performs blocking ONNX inference; call it from a worker
        thread in the UI application.
        """
        if total_samples is None:
            try:
                total = len(pcm)  # type: ignore[arg-type]
            except TypeError as exc:
                raise TypeError("pcm 必须支持 len() 或显式提供 total_samples") from exc
        else:
            total = int(total_samples)
        if total <= 0:
            return VadResult.unavailable(total, "音频为空，无法运行 VAD")
        if not self.available:
            return VadResult.unavailable(total, self._init_error or "VAD 不可用")

        try:
            sample_rate_array = np.array(SAMPLE_RATE, dtype=np.int64)
            state = np.zeros(VAD_STATE_SHAPE, dtype=np.float32)
            context = np.zeros((1, VAD_CONTEXT_SIZE), dtype=np.float32)
            frame_count = (total + VAD_FRAME_SIZE - 1) // VAD_FRAME_SIZE
            probabilities: list[float] = []
            for frame_index in range(frame_count):
                if cancel_event is not None and cancel_event.is_set():
                    raise ProcessingCancelled("已取消 VAD 分析")
                start = frame_index * VAD_FRAME_SIZE
                end = min(start + VAD_FRAME_SIZE, total)
                frame = np.zeros(VAD_FRAME_SIZE, dtype=np.float32)
                piece = np.asarray(pcm[start:end], dtype=np.float32)  # type: ignore[index]
                length = min(len(piece), VAD_FRAME_SIZE)
                if length > 0:
                    frame[:length] = piece[:length]
                model_input = np.concatenate((context, frame.reshape(1, -1)), axis=1)
                outputs = self._session.run(  # type: ignore[union-attr]
                    None,
                    {
                        "input": model_input.astype(np.float32, copy=False),
                        "state": state,
                        "sr": sample_rate_array,
                    },
                )
                probability = float(np.asarray(outputs[0]).reshape(-1)[0])
                if not math.isfinite(probability):
                    probability = 0.0
                probabilities.append(min(1.0, max(0.0, probability)))
                state = np.asarray(outputs[1], dtype=np.float32).reshape(VAD_STATE_SHAPE).copy()
                context = model_input[:, -VAD_CONTEXT_SIZE:].astype(np.float32, copy=True)
            return VadResult.from_probs(probabilities, total, self.config)
        except ProcessingCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - inference failure must degrade
            self._logger.warning("VAD 推理失败，将降级为仅按时间间隙断句：%s", exc)
            return VadResult.unavailable(total, f"{type(exc).__name__}: {exc}")


__all__ = [
    "VAD_CONTEXT_SIZE",
    "VAD_FRAME_SIZE",
    "VAD_MODEL_RELATIVE",
    "VAD_STATE_SHAPE",
    "SpeechSegment",
    "SileroVad",
    "VadModelNotFoundError",
    "VadResult",
    "bundled_vad_model_path",
    "segments_from_speech_mask",
    "smooth_probabilities",
]
