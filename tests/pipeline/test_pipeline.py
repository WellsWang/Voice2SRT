from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from voice2srt.audio.chunk_planner import AudioChunk
from voice2srt.audio.vad import VadResult
from voice2srt.audio.decoder import decode_audio
from voice2srt.config import AppConfig, ChunkingConfig, LayoutConfig
from voice2srt.core.errors import (
    AlignmentError,
    DecodeError,
    ModelOutOfMemoryError,
    ModelInferenceError,
    NoSpeechError,
    OutputWriteError,
    ProcessingCancelled,
)
from voice2srt.core.events import (
    DoneEvent,
    LogEvent,
    ProgressEvent,
    StageEvent,
)
from voice2srt.core.models import AlignedUnit, JobConfig
from voice2srt.models.fakes import FakeInstaller, write_fake_component
from voice2srt.models.manager import ModelManager
from voice2srt.pipeline import (
    PipelineResult,
    TranscriptionPipeline,
    _merge_chunks_to_transcript,
)
from voice2srt.subtitle.srt import samples_to_ms
from tests.audio.helpers import make_vad_from_intervals, write_sine_wav
from tests.models.helpers import make_paths
from tests.pipeline.fakes import (
    FakeStageRunner,
    FakeVadAnalyzer,
    default_char_units,
    make_pipeline_env,
)
from tests.text.helpers import make_units

pytestmark = pytest.mark.unit

TEXT = "你好，世界！"


def _gapped_units(text: str, audio_length: int) -> list[AlignedUnit]:
    if text == TEXT:
        return make_units(text, gaps=[0, 4000, 0], unit_samples=1000)
    return default_char_units(text, audio_length)


def _make_job(wav: Path, tmp_path: Path, *, keep: bool = True, output_dir: Path | None = None) -> JobConfig:
    return JobConfig(
        audio_path=wav,
        output_dir=output_dir,
        model_id="qwen3-asr-0.6b",
        keep_comma_period=keep,
    )


def _run(
    tmp_path: Path,
    *,
    keep: bool = True,
    asr_texts="你好，世界！",
    unit_builder=None,
    vad=None,
    stage_runner=None,
    audio_seconds: float = 0.5,
    output_dir: Path | None = None,
    config: AppConfig | None = None,
    decode_fn=None,
    manager=None,
    cancel_event: threading.Event | None = None,
):
    paths, default_manager, default_config = make_pipeline_env(tmp_path)
    manager = manager if manager is not None else default_manager
    config = config if config is not None else default_config
    wav = write_sine_wav(tmp_path / "audio.wav", audio_seconds)
    runner = stage_runner if stage_runner is not None else FakeStageRunner(
        asr_texts=asr_texts, unit_builder=unit_builder or _gapped_units
    )
    analyzer = vad if vad is not None else FakeVadAnalyzer(
        speech_intervals=[(0, 2200), (5800, 8000)]
    )
    pipeline = TranscriptionPipeline(
        manager,
        config,
        stage_runner=runner,
        vad_factory=lambda: analyzer,
        decode_fn=decode_fn,
    )
    events: list[object] = []
    job = _make_job(wav, tmp_path, keep=keep, output_dir=output_dir)
    result = pipeline.run(job, events.append, cancel_event)
    return result, events, runner, analyzer, paths, wav


# ---------------------------------------------------------------------------
# Full pipeline success / SRT output / events
# ---------------------------------------------------------------------------


def test_full_pipeline_writes_srt_progress_events_and_cleans_workspace(tmp_path):
    result, events, runner, analyzer, paths, wav = _run(tmp_path, keep=True)

    assert isinstance(result, PipelineResult)
    assert result.output_path == tmp_path / "audio.srt"
    assert result.cue_count == 2
    assert result.total_samples == 8000
    assert result.total_ms == 500
    assert result.chunk_count == 1
    assert result.keep_comma_period is True
    assert result.vad_available is True
    assert result.speech_segment_count >= 1
    expected_vad = FakeVadAnalyzer(
        speech_intervals=[(0, 2200), (5800, 8000)]
    ).analyze(np.zeros(8000, dtype=np.float32))
    assert result.speech_segment_count == len(expected_vad.speech_segments)
    assert result.language == "Chinese"
    assert result.asr_metrics["process"]["pid"] == 1001
    assert result.align_metrics["process"]["pid"] == 1002
    assert all("阅读速度" in warning for warning in result.warnings)

    # SRT format: UTF-8 BOM, CRLF, exact cue text and sample-based timing.
    payload = result.output_path.read_bytes()
    assert payload.startswith(b"\xef\xbb\xbf")
    assert payload.decode("utf-8-sig") == (
        "1\r\n00:00:00,000 --> 00:00:00,125\r\n你好，\r\n\r\n"
        "2\r\n00:00:00,375 --> 00:00:00,500\r\n世界！\r\n\r\n"
    )
    assert payload.count(b"\r\n") == 8

    # Fake stage requests reflect decoded PCM, chunk ranges and local VAD segments.
    assert runner.asr_calls == 1 and runner.align_calls == 1
    asr_request = runner.asr_requests[0]
    align_request = runner.align_requests[0]
    assert asr_request["stage"] == "asr"
    assert asr_request["component"]["id"] == "qwen3-asr-0.6b"
    assert asr_request["chunks"] == [{"index": 0, "start_sample": 0, "end_sample": 8000}]
    assert asr_request["pcm_path"] == str(Path(asr_request["pcm_path"]).resolve())
    assert Path(asr_request["pcm_path"]).is_file() is False  # workspace cleaned afterwards
    assert align_request["stage"] == "align"
    assert align_request["component"]["id"] == "qwen3-forced-aligner-0.6b"
    align_chunk = align_request["chunks"][0]
    assert align_chunk["text"] == "你好，世界！"
    assert align_chunk["language"] == "Chinese"
    assert len(align_chunk["vad_segments"]) == result.speech_segment_count
    assert align_chunk["vad_segments"][0][0] == 0
    assert align_chunk["vad_segments"][-1][1] <= 8000
    assert analyzer.calls == [8000]

    # Events: stage sequence, monotonic weighted progress capped at 99, DoneEvent last.
    stage_events = [event for event in events if isinstance(event, StageEvent)]
    assert [event.stage for event in stage_events] == [
        "decode",
        "vad",
        "asr",
        "align",
        "text",
        "write",
    ]
    progress = [event for event in events if isinstance(event, ProgressEvent)]
    assert progress
    assert all(event.total == 100 for event in progress)
    assert all(0 <= event.current <= 99 for event in progress)
    assert [event.current for event in progress] == sorted(event.current for event in progress)
    assert progress[0].current == 0
    assert progress[-1].current == 99
    # Per-stage fractional progress from ASR/align status callbacks is reflected.
    assert any(event.stage == "asr" and "第 1/1 块" in event.message for event in progress)
    assert any(event.stage == "asr" and "正在加载识别模型" in event.message for event in progress)
    assert any(event.stage == "align" and "正在对齐第 1/1 块" in event.message for event in progress)
    assert any(event.stage == "vad" for event in progress)
    assert events[-1].__class__ is DoneEvent
    done = events[-1]
    assert isinstance(done, DoneEvent)
    assert done.result is result
    assert done.message == "生成完成：audio.srt（2 条字幕）"

    logs = [event for event in events if isinstance(event, LogEvent)]
    log_texts = [event.message for event in logs]
    assert any("已解码 audio.wav" in text for text in log_texts)
    assert any(
        f"VAD 完成：{result.speech_segment_count} 个语音段，规划 1 个分块" in text
        for text in log_texts
    )
    assert any("识别完成：1 个分块" in text for text in log_texts)
    assert any("对齐完成：1 个分块" in text for text in log_texts)
    assert any("已写出字幕" in text for text in log_texts)
    # Subtitle text itself is not written to logs.
    assert all("你好，世界！" not in text for text in log_texts)

    # Workspace was created under temp_dir and removed on success.
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


def test_pipeline_keep_punctuation_false_keeps_timing_and_removes_comma(tmp_path):
    result_t, events_t, _, _, _, _ = _run(tmp_path / "keep", keep=True)
    result_f, events_f, _, _, _, _ = _run(tmp_path / "drop", keep=False)
    text_t = result_t.output_path.read_text(encoding="utf-8-sig")
    text_f = result_f.output_path.read_text(encoding="utf-8-sig")
    assert "你好，" in text_t and "世界！" in text_t
    assert "你好，" not in text_f and "你好" in text_f and "世界！" in text_f
    assert result_t.cue_count == result_f.cue_count == 2
    assert result_t.total_samples == result_f.total_samples == 8000
    assert "00:00:00,000 --> 00:00:00,125" in text_t
    assert "00:00:00,375 --> 00:00:00,500" in text_t
    assert "00:00:00,000 --> 00:00:00,125" in text_f
    assert "00:00:00,375 --> 00:00:00,500" in text_f
    assert result_t.keep_comma_period is True and result_f.keep_comma_period is False


def test_pipeline_normalizes_cjk_spaces_and_attached_chinese_numerals_before_align(tmp_path):
    raw_text = "你 好，这台 Freedom一百 终端 ADM三A。"
    result, _events, runner, _analyzer, _paths, _wav = _run(
        tmp_path,
        asr_texts=raw_text,
        unit_builder=default_char_units,
    )
    # Alignment text protects Latin words around punctuation with spaces;
    # final cues use the canonical normalized text without those spaces.
    expected_aligned = "你好，这台 Freedom 100 终端 ADM3A 。"
    assert runner.align_requests[0]["chunks"][0]["text"] == expected_aligned
    srt_text = result.output_path.read_text(encoding="utf-8-sig")
    flat_text = srt_text.replace("\r\n", " ").replace("\n", " ")
    assert "你 好" not in srt_text
    assert "Freedom 100" in flat_text
    assert "ADM3A" in flat_text
    assert "Freedom一百" not in srt_text
    assert "ADM三A" not in srt_text


def test_pipeline_custom_output_directory(tmp_path):
    out_dir = tmp_path / "custom" / "subs"
    result, _, _, _, _, _ = _run(tmp_path, output_dir=out_dir)
    assert result.output_path == out_dir / "audio.srt"
    assert result.output_path.is_file()


def test_pipeline_overwrites_existing_target_only_on_success(tmp_path):
    target = tmp_path / "audio.srt"
    target.write_text("old subtitle", encoding="utf-8")
    result, _, _, _, _, _ = _run(tmp_path)
    assert result.output_path == target
    replaced = target.read_text(encoding="utf-8-sig")
    assert "你好，" in replaced and "世界！" in replaced
    assert "old subtitle" not in replaced


def test_pipeline_multi_chunk_requests_and_global_timing(tmp_path):
    paths, manager, _default = make_pipeline_env(tmp_path)
    config = AppConfig(
        paths=paths,
        chunking=ChunkingConfig(target_s=0.5, max_s=1.0),
        layout=LayoutConfig(),
    )
    total = 64000
    intervals = [(0, 6000), (18000, 24000), (36000, 42000), (52000, 58000)]
    vad_result = make_vad_from_intervals(intervals, total)
    analyzer = FakeVadAnalyzer(result=vad_result)
    texts = ["第一段。", "第二段。", "第三段。", "第四段。"]
    runner = FakeStageRunner(
        asr_texts=lambda index, chunk: texts[index % len(texts)],
        unit_builder=default_char_units,
    )
    wav = write_sine_wav(tmp_path / "multi.wav", total / 16000)
    pipeline = TranscriptionPipeline(
        manager,
        config,
        stage_runner=runner,
        vad_factory=lambda: analyzer,
    )
    events: list[object] = []
    result = pipeline.run(
        JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
        events.append,
    )
    asr_chunks = runner.asr_requests[0]["chunks"]
    align_chunks = runner.align_requests[0]["chunks"]
    assert len(asr_chunks) == len(align_chunks) == result.chunk_count == 4
    assert [chunk["start_sample"] for chunk in asr_chunks] == [0, 12032, 28032, 44032]
    # Align requests carry each chunk's text and clipped local VAD segments.
    assert [chunk["text"] for chunk in align_chunks] == texts
    assert align_chunks[0]["vad_segments"] == [[0, 6144]]
    assert align_chunks[1]["vad_segments"] == [[5888, 12032]]
    assert align_chunks[2]["vad_segments"] == [[7808, 13952]]
    assert align_chunks[3]["vad_segments"] == [[8192, 13824]]
    assert result.total_samples == total
    assert result.total_ms == 4000
    assert result.cue_count >= 1
    srt_text = result.output_path.read_text(encoding="utf-8-sig")
    for text in texts:
        # Punctuation may be rebuilt, but the four chunk texts' words are present.
        for ch in text.rstrip("。"):
            assert ch in srt_text
    # Cue times come from global sample offsets, not reset per chunk.
    assert "00:00:00,000 -->" in srt_text
    # The last cue cannot exceed the decoded duration.
    import re

    ends = re.findall(r"--> (\d\d):(\d\d):(\d\d),(\d{3})", srt_text)
    assert ends
    last_end_ms = (
        int(ends[-1][0]) * 3600000 + int(ends[-1][1]) * 60000 + int(ends[-1][2]) * 1000 + int(ends[-1][3])
    )
    assert 0 < last_end_ms <= result.total_ms
    # All stage VAD segments were passed to the align stage; workspace cleaned.
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


# ---------------------------------------------------------------------------
# Global transcript merge helper
# ---------------------------------------------------------------------------


def test_merge_chunks_offsets_ascii_separator_and_overlap_ownership():
    chunks = [
        AudioChunk(0, start_sample=0, end_sample=2000, owned_start_sample=0, owned_end_sample=1000),
        AudioChunk(1, start_sample=500, end_sample=3000, owned_start_sample=1000, owned_end_sample=3000),
    ]
    # Each chunk text is "A B X"; chunk 0 owns A/B, chunk 1 owns X (overlap).
    align_chunks = {
        0: SimpleNamespace(
            units=(
                AlignedUnit("A", 0, 1, 0, 400),
                AlignedUnit("B", 2, 3, 600, 900),  # midpoint 750 < 1000 -> owned left
                AlignedUnit("X", 4, 5, 1100, 1500),  # midpoint 1300 -> owned right, dropped left
            )
        ),
        1: SimpleNamespace(
            units=(
                AlignedUnit("A", 0, 1, 200, 400),  # midpoint 300 -> dropped right
                AlignedUnit("B", 2, 3, 600, 900),  # midpoint 750 -> dropped right
                AlignedUnit("X", 4, 5, 1100, 1500),  # midpoint 1300 -> owned right
            )
        ),
    }
    asr_chunks = {
        0: SimpleNamespace(text="A B X"),
        1: SimpleNamespace(text="A B X"),
    }
    text, units = _merge_chunks_to_transcript(chunks, align_chunks, asr_chunks)
    # Left keeps "A B" (drops tail X); right drops head A/B and trims to X.
    # ASCII words across chunks are separated by one space.
    assert text == "A B X"
    assert [(u.text, u.char_start, u.char_end, u.start_sample, u.end_sample) for u in units] == [
        ("A", 0, 1, 0, 400),
        ("B", 2, 3, 600, 900),
        ("X", 4, 5, 1100, 1500),
    ]


def test_merge_chunks_trim_head_and_time_overlap_errors():
    chunks = [
        AudioChunk(0, start_sample=0, end_sample=1000, owned_start_sample=0, owned_end_sample=500),
        AudioChunk(1, start_sample=300, end_sample=2000, owned_start_sample=500, owned_end_sample=2000),
    ]
    align_chunks = {
        0: SimpleNamespace(units=(AlignedUnit("A", 0, 1, 100, 300),)),
        1: SimpleNamespace(
            units=(
                AlignedUnit("OLD", 0, 3, 50, 150),  # midpoint 100 < 500 -> drop head
                AlignedUnit("C", 4, 5, 600, 900),  # owned right; "OLD C!" char 4 is C
            )
        ),
    }
    asr_chunks = {0: SimpleNamespace(text="A"), 1: SimpleNamespace(text="OLD C!")}
    text, units = _merge_chunks_to_transcript(chunks, align_chunks, asr_chunks)
    assert text == "A C!"  # left "A" + ASCII separator + right trimmed to "C!"
    assert [(u.text, u.char_start) for u in units] == [("A", 0), ("C", 2)]

    # Overlapping global timings are rejected as AlignmentError.
    bad_align = {
        0: SimpleNamespace(units=(AlignedUnit("A", 0, 1, 0, 900),)),
        1: SimpleNamespace(
            units=(
                AlignedUnit("OLD", 0, 3, 50, 100),
                AlignedUnit("C", 4, 5, 500, 1000),
            )
        ),
    }
    with pytest.raises(AlignmentError, match="时间倒退或重叠"):
        _merge_chunks_to_transcript(chunks, bad_align, asr_chunks)

    # Missing stage chunks or invalid char mapping.
    with pytest.raises(ModelInferenceError, match="缺少分块 1"):
        _merge_chunks_to_transcript(chunks, {0: align_chunks[0]}, asr_chunks)
    bad_chars = {
        0: SimpleNamespace(units=(AlignedUnit("A", 0, 1, 0, 100),)),
        1: SimpleNamespace(
            units=(
                AlignedUnit("OLD", 0, 3, 50, 100),
                AlignedUnit("C", 10, 11, 600, 900),
            )
        ),
    }
    with pytest.raises(AlignmentError, match="区间无效"):
        _merge_chunks_to_transcript(chunks, bad_chars, asr_chunks)


# ---------------------------------------------------------------------------
# Cancellation checkpoints
# ---------------------------------------------------------------------------


def test_pipeline_cancel_before_start_and_during_decode(tmp_path):
    # Pre-set cancel event: no decode/stage calls, no SRT, no workspace residue.
    cancel = threading.Event()
    cancel.set()
    paths, manager, config = make_pipeline_env(tmp_path)
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    analyzer = FakeVadAnalyzer()
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    pipeline = TranscriptionPipeline(
        manager, config, stage_runner=runner, vad_factory=lambda: analyzer
    )
    events: list[object] = []
    with pytest.raises(ProcessingCancelled):
        pipeline.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            events.append,
            cancel,
        )
    assert not (tmp_path / "audio.srt").exists()
    assert runner.asr_calls == 0 and runner.align_calls == 0
    assert analyzer.calls == []
    assert list(paths.temp_dir.glob("voice2srt-*")) == []
    assert events == []

    # Cancel raised by FFmpeg decode propagates and clears workspace.
    def cancelled_decode(audio_path, workspace, *, cancel_event=None, ffmpeg_path=None):
        raise ProcessingCancelled("已取消音频解码")

    pipeline2 = TranscriptionPipeline(
        manager, config, stage_runner=runner, vad_factory=lambda: analyzer, decode_fn=cancelled_decode
    )
    with pytest.raises(ProcessingCancelled):
        pipeline2.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            events.append,
            threading.Event(),
        )
    assert not (tmp_path / "audio.srt").exists()
    assert runner.asr_calls == 0 and runner.align_calls == 0
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


def test_pipeline_cancel_during_vad_and_after_asr_skips_later_stages(tmp_path):
    # Cancel set by VAD analyzer -> raises before ASR.
    cancel_vad = threading.Event()
    vad = FakeVadAnalyzer(on_analyze=lambda event: event.set() if event else None)
    paths, manager, config = make_pipeline_env(tmp_path / "vad")
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    wav = write_sine_wav(tmp_path / "vad" / "audio.wav", 0.5)
    pipeline = TranscriptionPipeline(
        manager, config, stage_runner=runner, vad_factory=lambda: vad
    )
    with pytest.raises(ProcessingCancelled):
        pipeline.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            lambda _e: None,
            cancel_vad,
        )
    assert runner.asr_calls == 0 and not (wav.with_suffix(".srt")).exists()
    assert list(paths.temp_dir.glob("voice2srt-*")) == []

    # Cancel set near the end of ASR -> pipeline cancels before starting align.
    cancel_asr = threading.Event()
    runner2 = FakeStageRunner(
        asr_texts=TEXT, unit_builder=_gapped_units, cancel_after_asr=True
    )
    analyzer2 = FakeVadAnalyzer()
    wav2 = write_sine_wav(tmp_path / "asr" / "audio.wav", 0.5)
    pipeline2 = TranscriptionPipeline(
        manager, config, stage_runner=runner2, vad_factory=lambda: analyzer2
    )
    with pytest.raises(ProcessingCancelled):
        pipeline2.run(
            JobConfig(audio_path=wav2, output_dir=None, model_id="qwen3-asr-0.6b"),
            lambda _e: None,
            cancel_asr,
        )
    assert runner2.asr_calls == 1 and runner2.align_calls == 0
    assert not wav2.with_suffix(".srt").exists()

    # Cancel during align keeps a pre-existing SRT untouched and cleans workspace.
    target = tmp_path / "align" / "audio.srt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("old subtitle", encoding="utf-8")
    cancel_align = threading.Event()
    runner3 = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    align_error_runner = FakeStageRunner(
        asr_texts=TEXT,
        unit_builder=_gapped_units,
    )

    def on_align(request, event):
        event.set()
        raise ProcessingCancelled("已取消对齐")

    align_error_runner.on_align = on_align
    wav3 = write_sine_wav(tmp_path / "align" / "audio.wav", 0.5)
    pipeline3 = TranscriptionPipeline(
        manager, config, stage_runner=align_error_runner, vad_factory=lambda: FakeVadAnalyzer()
    )
    with pytest.raises(ProcessingCancelled):
        pipeline3.run(
            JobConfig(audio_path=wav3, output_dir=None, model_id="qwen3-asr-0.6b"),
            lambda _e: None,
            cancel_align,
        )
    assert align_error_runner.asr_calls == 1 and align_error_runner.align_calls == 1
    assert target.read_text(encoding="utf-8") == "old subtitle"
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


# ---------------------------------------------------------------------------
# Errors and degradation
# ---------------------------------------------------------------------------


def test_pipeline_decode_error_no_srt_and_clean_workspace(tmp_path):
    paths, manager, config = make_pipeline_env(tmp_path)
    wav = write_sine_wav(tmp_path / "bad.wav", 0.2)
    wav.write_bytes(b"not really audio")
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    pipeline = TranscriptionPipeline(
        manager, config, stage_runner=runner, vad_factory=lambda: FakeVadAnalyzer()
    )
    events: list[object] = []
    with pytest.raises(DecodeError):
        pipeline.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            events.append,
        )
    assert not wav.with_suffix(".srt").exists()
    assert runner.asr_calls == 0
    assert list(paths.temp_dir.glob("voice2srt-*")) == []
    assert any(isinstance(e, StageEvent) and e.stage == "decode" for e in events)


def test_pipeline_default_vad_factory_passes_vad_config_keyword(tmp_path, monkeypatch):
    import voice2srt.pipeline as pipeline_module
    from voice2srt.config import VadConfig

    captured: dict = {}
    analyzer = FakeVadAnalyzer(speech_intervals=[(0, 2200), (5800, 8000)])

    class FakeSileroVad:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

        def analyze(self, pcm, *, total_samples=None, cancel_event=None):
            return analyzer.analyze(pcm, total_samples=total_samples, cancel_event=cancel_event)

    monkeypatch.setattr(pipeline_module, "SileroVad", FakeSileroVad)
    paths, manager, _config = make_pipeline_env(tmp_path)
    vad_config = VadConfig(threshold=0.6, smoothing_window_frames=3, min_speech_ms=200, min_silence_ms=120)
    config = AppConfig(paths=paths, vad=vad_config)
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    pipeline = TranscriptionPipeline(manager, config, stage_runner=runner)
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    result = pipeline.run(
        JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
        lambda _e: None,
    )
    assert captured["args"] == ()
    assert captured["kwargs"] == {"config": vad_config}
    assert result.vad_available is True
    assert result.output_path.is_file()


def test_pipeline_vad_failure_degrades_and_still_writes_srt(tmp_path):
    vad = FakeVadAnalyzer(error=RuntimeError("onnx exploded"))
    result, events, runner, _, paths, _ = _run(tmp_path, vad=vad)
    assert result.vad_available is False
    assert result.speech_segment_count == 0
    assert any("VAD 不可用，按时间间隙断句" in warning for warning in result.warnings)
    logs = [event for event in events if isinstance(event, LogEvent)]
    assert any(
        event.level == "WARNING" and "VAD 不可用，按时间间隙断句" in event.message
        for event in logs
    )
    assert result.output_path.is_file()
    assert runner.asr_requests[0]["chunks"][0]["end_sample"] == 8000
    assert runner.align_requests[0]["chunks"][0]["vad_segments"] == []
    assert list(paths.temp_dir.glob("voice2srt-*")) == []


def test_pipeline_asr_alignment_and_no_speech_errors_preserve_old_srt(tmp_path):
    # Existing target must remain untouched on every failure path.
    target = tmp_path / "audio.srt"
    target.write_text("old subtitle", encoding="utf-8")

    # ASR OOM propagates with the lightweight-model/CPU hint.
    oom_runner = FakeStageRunner(
        asr_texts=TEXT,
        unit_builder=_gapped_units,
        asr_error=ModelOutOfMemoryError(
            "显存不足：语音识别失败。请改用更轻量的本地模型（例如 Qwen3-ASR-0.6B），或使用 CPU 模式后重试。"
        ),
    )
    with pytest.raises(ModelOutOfMemoryError, match="改用更轻量的本地模型"):
        _run(tmp_path / "asr", stage_runner=oom_runner)
    assert target.read_text(encoding="utf-8") == "old subtitle"

    # ASR plain failure propagates.
    bad_asr = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units, asr_error=ModelInferenceError("识别子进程异常退出"))
    with pytest.raises(ModelInferenceError, match="识别子进程异常退出"):
        _run(tmp_path / "asr2", stage_runner=bad_asr)

    # Empty transcript -> NoSpeechError before the align stage.
    empty_asr = FakeStageRunner(asr_texts="", unit_builder=_gapped_units)
    with pytest.raises(NoSpeechError, match="未检测到可识别的语音内容"):
        _run(tmp_path / "empty", stage_runner=empty_asr)
    assert empty_asr.asr_calls == 1 and empty_asr.align_calls == 0

    # Whole align failure becomes AlignmentError and leaves old SRT untouched.
    align_runner = FakeStageRunner(
        asr_texts=TEXT,
        unit_builder=_gapped_units,
        align_error=AlignmentError("分块 0 对齐失败（已尝试 3 次）：模拟失败"),
    )
    paths, manager, config = make_pipeline_env(tmp_path / "align")
    # Put existing target in this separate audio directory and rerun pipeline directly.
    wav = write_sine_wav(tmp_path / "align" / "audio.wav", 0.5)
    old = tmp_path / "align" / "audio.srt"
    old.write_text("old subtitle", encoding="utf-8")
    pipeline = TranscriptionPipeline(
        manager, config, stage_runner=align_runner, vad_factory=lambda: FakeVadAnalyzer()
    )
    events: list[object] = []
    with pytest.raises(AlignmentError, match="分块 0 对齐失败"):
        pipeline.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            events.append,
        )
    assert old.read_text(encoding="utf-8") == "old subtitle"
    assert align_runner.align_calls == 1
    assert list(paths.temp_dir.glob("voice2srt-*")) == []
    # Error stage event sequence stops at align and no DoneEvent is emitted.
    assert not any(isinstance(e, DoneEvent) for e in events)
    assert [e.stage for e in events if isinstance(e, StageEvent)][-1] == "align"


def test_pipeline_write_failure_preserves_existing_file_and_cleans_workspace(tmp_path):
    target = tmp_path / "audio.srt"
    target.mkdir()  # output path is a directory -> OutputWriteError
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    paths, manager, config = make_pipeline_env(tmp_path)
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    pipeline = TranscriptionPipeline(
        manager, config, stage_runner=runner, vad_factory=lambda: FakeVadAnalyzer()
    )
    events: list[object] = []
    with pytest.raises(OutputWriteError):
        pipeline.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            events.append,
        )
    assert target.is_dir()
    assert list(tmp_path.glob(".audio.srt.tmp")) == []
    assert list(paths.temp_dir.glob("voice2srt-*")) == []
    assert not any(isinstance(e, DoneEvent) for e in events)


def test_pipeline_cancel_after_text_before_write_skips_write(tmp_path):
    # Cancel is requested by the last text-stage progress update via event injection.
    paths, manager, config = make_pipeline_env(tmp_path)
    runner = FakeStageRunner(asr_texts=TEXT, unit_builder=_gapped_units)
    wav = write_sine_wav(tmp_path / "audio.wav", 0.5)
    pipeline = TranscriptionPipeline(
        manager, config, stage_runner=runner, vad_factory=lambda: FakeVadAnalyzer()
    )
    cancel = threading.Event()

    def emit(event):
        if isinstance(event, StageEvent) and event.stage == "write":
            # too late: pipeline checks cancel before begin write? Actually begin write
            # happens after text check; cancel set here triggers _check_cancel after begin.
            cancel.set()

    with pytest.raises(ProcessingCancelled):
        pipeline.run(
            JobConfig(audio_path=wav, output_dir=None, model_id="qwen3-asr-0.6b"),
            emit,
            cancel,
        )
    assert not (tmp_path / "audio.srt").exists()
    assert list(paths.temp_dir.glob("voice2srt-*")) == []
