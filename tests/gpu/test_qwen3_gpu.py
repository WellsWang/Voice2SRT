"""Slow GPU integration tests using locally installed Qwen3 models.

Skipped automatically when the local weights/30 s clip are absent. Run with:
    .\\.venv312\\Scripts\\python.exe -m pytest tests/gpu -m gpu -q -s
"""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from voice2srt.align.validation import validate_alignment
from voice2srt.workers.contracts import (
    AlignChunkInput,
    AsrChunkInput,
    make_align_request,
    make_asr_request,
)
from voice2srt.workers.stage_runner import StageRunner
from tests.adapters.helpers import write_f32_pcm

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

LOCAL_ROOT = Path(os.environ.get("LOCALAPPDATA", "")) / "Voice2SRT"
CLIP_WAV = LOCAL_ROOT / "m0_work" / "sample_120s_30s.wav"


def _latest_component_dir(root: Path, component_id: str) -> Path | None:
    base = root / component_id
    if not base.is_dir():
        return None
    for child in sorted(base.iterdir(), reverse=True):
        if child.is_dir() and (child / "complete.json").is_file():
            return child
    return None


def _discover_models() -> tuple[Path, list[tuple[str, Path]], dict[str, Path]]:
    managed_root = LOCAL_ROOT / "models"
    m0_root = LOCAL_ROOT / "m0_models_ms"
    aligner = _latest_component_dir(managed_root, "qwen3-forced-aligner-0.6b")
    if aligner is None and (m0_root / "qwen3-forced-aligner-0.6b").is_dir():
        aligner = m0_root / "qwen3-forced-aligner-0.6b"
    models: list[tuple[str, Path]] = []
    asr_06 = _latest_component_dir(managed_root, "qwen3-asr-0.6b")
    if asr_06 is not None:
        models.append(("0.6B", asr_06))
    asr_17 = _latest_component_dir(managed_root, "qwen3-asr-1.7b")
    if asr_17 is None and (m0_root / "qwen3-asr-1.7b" / "config.json").is_file():
        asr_17 = m0_root / "qwen3-asr-1.7b"
    if asr_17 is not None:
        models.append(("1.7B", asr_17))
    return managed_root, models, {"aligner": aligner} if aligner is not None else {}


def _load_clip_f32() -> tuple[np.ndarray, int]:
    with wave.open(str(CLIP_WAV), "rb") as handle:
        if handle.getframerate() != 16000 or handle.getsampwidth() != 2:
            pytest.skip("30 s clip is not 16 kHz 16-bit PCM")
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples.astype("<f4"), len(samples)


def test_real_sample_chunk_runs_isolated_asr_then_aligner(tmp_path):
    if not CLIP_WAV.is_file():
        pytest.skip("local 30 s sample clip not available")
    _root, models, extras = _discover_models()
    aligner_dir = extras.get("aligner")
    if aligner_dir is None or not models:
        pytest.skip("local Qwen3 ASR/aligner model directories not available")

    pcm, total = _load_clip_f32()
    pcm_path = write_f32_pcm(tmp_path / "audio.f32", pcm)
    runner = StageRunner(poll_interval=0.1)

    for label, asr_dir in models:
        workspace = tmp_path / f"model_{label}"
        asr_output = runner.run_asr(
            make_asr_request(
                pcm_path,
                component_id=f"qwen3-asr-{label}",
                adapter="qwen3_asr",
                model_dir=asr_dir,
                chunks=[AsrChunkInput(0, 0, total)],
            ),
            workspace / "asr",
        )
        transcript = asr_output.chunks[0]
        assert transcript.text.strip(), f"{label} produced empty transcript"
        assert transcript.language, f"{label} produced empty language"
        assert asr_output.metrics["chunk_count"] == 1

        align_output = runner.run_align(
            make_align_request(
                pcm_path,
                component_id="qwen3-forced-aligner-0.6b",
                adapter="qwen3_forced_aligner",
                model_dir=aligner_dir,
                chunks=[
                    AlignChunkInput(
                        0,
                        0,
                        total,
                        transcript.text,
                        transcript.language,
                        (),
                    )
                ],
            ),
            workspace / "align",
        )
        aligned = align_output.chunks[0]
        report = validate_alignment(aligned.units, transcript.text, total, chunk_index=0)
        assert report.unit_count == len(aligned.units) > 0
        assert report.covered_kept_chars == report.kept_chars
        assert all(0 <= unit.start_sample <= unit.end_sample <= total for unit in aligned.units)
        # Separate stage processes: ASR exits before alignment starts.
        asr_pid = asr_output.metrics["process"]["pid"]
        align_pid = align_output.metrics["process"]["pid"]
        assert asr_pid != align_pid
        assert aligned.mode == "direct"

        asr_metrics = asr_output.metrics
        align_metrics = align_output.metrics
        if str(asr_metrics.get("device", "")).startswith("cuda"):
            assert asr_metrics["peak_vram_mb"] > 0
            assert align_metrics["peak_vram_mb"] > 0
            # Aligner runs in a fresh process and should stay near M0's ~2 GB,
            # never carrying the ASR process's VRAM peak.
            assert align_metrics["peak_vram_mb"] < 3000.0, (
                f"aligner peak {align_metrics['peak_vram_mb']} MB suggests shared CUDA process"
            )
            if label == "1.7B":
                assert asr_metrics["peak_vram_mb"] > align_metrics["peak_vram_mb"]
        print(
            f"[{label}] asr_pid={asr_pid} align_pid={align_pid} "
            f"asr_vram={asr_metrics.get('peak_vram_mb')}MB align_vram={align_metrics.get('peak_vram_mb')}MB "
            f"units={len(aligned.units)} chars={report.covered_kept_chars}/{report.kept_chars}"
        )
