from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from voice2srt.align.mapping import is_alignment_kept_char
from voice2srt.align.validation import validate_alignment
from voice2srt.core.errors import AlignmentError, ModelInferenceError, ModelLoadError, ModelOutOfMemoryError
from voice2srt.core.models import AlignedUnit
from voice2srt.workers.align_stage import execute_align_stage, main as align_main
from voice2srt.workers.asr_stage import execute_asr_stage
from voice2srt.workers.contracts import (
    AlignChunkInput,
    AsrChunkInput,
    make_align_request,
    make_asr_request,
)
from voice2srt.workers.stage_common import read_json_file, write_status
from tests.adapters.helpers import FakeEngine, FakeAsrLoader, FakeAsrWrapper, write_f32_pcm
from tests.adapters.test_recovery import valid_units

pytestmark = pytest.mark.unit


def _pcm(tmp_path: Path, total: int = 3000) -> Path:
    values = np.linspace(-1.0, 1.0, total, dtype=np.float32)
    return write_f32_pcm(tmp_path / "audio.f32", values)


def _asr_request(tmp_path: Path, pcm: Path, *, start=0, end=1000, index=0) -> dict:
    return make_asr_request(
        pcm,
        component_id="qwen3-asr-test",
        adapter="qwen3_asr",
        model_dir=tmp_path / "asr model",
        chunks=[AsrChunkInput(index=index, start_sample=start, end_sample=end)],
        device="cpu",
    )


class FakeAligner:
    """Minimal aligner object for execute_align_stage tests (no recovery overrides)."""

    def __init__(self, responses=None, *, load_error=None):
        self.responses = list(responses or [])
        self.load_error = load_error
        self.load_calls = 0
        self.calls: list[dict] = []
        self.device = "cpu"
        self.dtype = None

    def load(self):
        self.load_calls += 1
        if self.load_error is not None:
            raise self.load_error
        return self

    def align(self, audio, text, language):
        self.calls.append({"length": len(audio), "text": text, "language": language})
        if self.responses:
            response = self.responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            if callable(response):
                return response(len(audio), text)
            return response
        return valid_units(text, start=0, end=len(audio))


def _align_request(tmp_path: Path, pcm: Path, *, chunks=None) -> dict:
    items = chunks or [
        AlignChunkInput(
            index=0,
            start_sample=0,
            end_sample=2000,
            text="你好世界",
            language="Chinese",
            vad_segments=((0, 1000), (1000, 2000)),
        )
    ]
    return make_align_request(
        pcm,
        component_id="aligner-test",
        adapter="qwen3_forced_aligner",
        model_dir=tmp_path / "aligner model",
        chunks=items,
        device="cpu",
    )


# ---------------------------------------------------------------------------
# ASR stage
# ---------------------------------------------------------------------------


def test_contract_builders_validate_and_serialize(tmp_path):
    pcm = _pcm(tmp_path)
    request = make_asr_request(
        pcm,
        component_id="asr",
        adapter="qwen3_asr",
        model_dir=tmp_path / "m",
        chunks=[AsrChunkInput(2, 10, 20)],
    )
    assert request["schema_version"] == 1
    assert request["stage"] == "asr"
    assert request["sample_rate"] == 16000
    assert request["chunks"] == [{"index": 2, "start_sample": 10, "end_sample": 20}]
    assert request["component"]["model_dir"] == str((tmp_path / "m").resolve())

    align_req = make_align_request(
        pcm,
        component_id="aligner",
        adapter="qwen3_forced_aligner",
        model_dir=tmp_path / "a",
        chunks=[
            AlignChunkInput(
                index=1,
                start_sample=100,
                end_sample=300,
                text="你好",
                language="Chinese",
                vad_segments=((0, 50), (60, 200)),
            )
        ],
    )
    assert align_req["chunks"][0]["vad_segments"] == [[0, 50], [60, 200]]
    assert align_req["chunks"][0]["text"] == "你好"

    with pytest.raises(ValueError):
        make_asr_request(pcm, component_id="a", adapter="x", model_dir="m", chunks=[])
    with pytest.raises(ValueError):
        AsrChunkInput(0, 10, 10)
    with pytest.raises(TypeError):
        AsrChunkInput(True, 0, 10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AlignChunkInput(0, 0, 100, "hi", vad_segments=((0, 101),))
    with pytest.raises(ValueError):
        AlignChunkInput(0, 0, 100, "hi", vad_segments=((-1, 10),))
    with pytest.raises(ValueError):
        make_align_request(pcm, component_id="a", adapter="x", model_dir="m", chunks=[])


def test_execute_asr_stage_returns_chunks_and_metrics(tmp_path):
    pcm = _pcm(tmp_path, total=3000)
    request = make_asr_request(
        pcm,
        component_id="qwen3-asr-test",
        adapter="qwen3_asr",
        model_dir=tmp_path / "asr model",
        chunks=[AsrChunkInput(0, 0, 1000), AsrChunkInput(1, 1000, 2600)],
        device="cpu",
    )
    engine = FakeEngine(texts=[("你好，世界！", "Chinese"), ("", "")])
    statuses: list[dict] = []
    result = execute_asr_stage(
        request,
        engine_factory=lambda component, options: engine,
        status_callback=statuses.append,
    )
    assert result["schema_version"] == 1
    assert result["stage"] == "asr"
    assert result["component_id"] == "qwen3-asr-test"
    assert result["adapter"] == "qwen3_asr"
    assert [chunk["index"] for chunk in result["chunks"]] == [0, 1]
    assert result["chunks"][0]["text"] == "你好，世界！"
    assert result["chunks"][0]["language"] == "Chinese"
    assert result["chunks"][0]["start_sample"] == 0 and result["chunks"][0]["end_sample"] == 1000
    assert result["chunks"][1]["text"] == "" and result["chunks"][1]["end_sample"] == 2600
    assert "infer_s" in result["chunks"][0]
    # Audio slices are exact copies of the requested global PCM ranges.
    assert len(engine.audio_calls) == 2
    assert engine.audio_calls[0].shape == (1000,)
    assert engine.audio_calls[1].shape == (1600,)
    assert engine.audio_calls[1][0] == pytest.approx(np.linspace(-1.0, 1.0, 3000, dtype=np.float32)[1000])
    assert engine.load_calls == 1
    metrics = result["metrics"]
    assert metrics["stage"] == "asr"
    assert metrics["chunk_count"] == 2
    assert metrics["device"] == "cpu"
    assert metrics["process"]["pid"] > 0
    assert metrics["load_s"] >= 0 and metrics["infer_s"] >= 0 and metrics["total_s"] >= 0
    # status sequence: loading -> running 0 -> running 1 -> running 2 -> done
    assert statuses[0]["phase"] == "loading"
    assert statuses[-1]["phase"] == "done"
    assert [s.get("current") for s in statuses if s["phase"] == "running"] == [0, 1, 2]


def test_execute_asr_stage_errors_are_translated_and_memmap_closed(tmp_path):
    pcm = _pcm(tmp_path, total=2000)
    request = _asr_request(tmp_path, pcm, end=1000)
    engine = FakeEngine(error=RuntimeError("CUDA out of memory"))
    with pytest.raises(ModelOutOfMemoryError) as excinfo:
        execute_asr_stage(request, engine_factory=lambda c, o: engine)
    assert "改用更轻量的本地模型" in str(excinfo.value)

    engine2 = FakeEngine(error=RuntimeError("decoder exploded"))
    with pytest.raises(ModelInferenceError, match="语音识别失败：decoder exploded"):
        execute_asr_stage(request, engine_factory=lambda c, o: engine2)

    engine3 = FakeEngine(load_error=RuntimeError("bad weights"))
    with pytest.raises(ModelInferenceError, match="加载识别模型失败：bad weights"):
        execute_asr_stage(request, engine_factory=lambda c, o: engine3)

    # Invalid ranges / duplicate indices / missing PCM are request errors.
    bad = dict(request)
    bad["chunks"] = [{"index": 0, "start_sample": 0, "end_sample": 999999}]
    with pytest.raises(ValueError, match="采样范围无效"):
        execute_asr_stage(bad, engine_factory=lambda c, o: FakeEngine())
    dup = dict(request)
    dup["chunks"] = [
        {"index": 0, "start_sample": 0, "end_sample": 100},
        {"index": 0, "start_sample": 100, "end_sample": 200},
    ]
    with pytest.raises(ValueError, match="重复的分块序号"):
        execute_asr_stage(dup, engine_factory=lambda c, o: FakeEngine())
    missing = dict(request)
    missing["pcm_path"] = str(tmp_path / "missing.f32")
    with pytest.raises(ValueError, match="找不到解码 PCM"):
        execute_asr_stage(missing, engine_factory=lambda c, o: FakeEngine())

    # Cancellation raised by the engine propagates unchanged.
    from voice2srt.core.errors import ProcessingCancelled

    cancelled = FakeEngine(error=ProcessingCancelled("已取消识别"))
    with pytest.raises(ProcessingCancelled):
        execute_asr_stage(request, engine_factory=lambda c, o: cancelled)


def test_execute_asr_stage_default_factory_creates_real_adapter_with_local_loader(monkeypatch, tmp_path):
    # Default factory path: patch create_asr_adapter in asr_stage module to
    # verify adapter name/model_dir/options are passed through.
    import voice2srt.workers.asr_stage as asr_stage

    pcm = _pcm(tmp_path, total=1000)
    request = _asr_request(tmp_path, pcm, end=1000)
    captured = {}

    class Adapter(FakeEngine):
        pass

    def fake_create(adapter_name, model_dir, **kwargs):
        captured["adapter"] = adapter_name
        captured["model_dir"] = model_dir
        captured["kwargs"] = kwargs
        return Adapter(texts=[("ok", "English")])

    monkeypatch.setattr(asr_stage, "create_asr_adapter", fake_create)
    result = execute_asr_stage(request)
    assert captured["adapter"] == "qwen3_asr"
    assert captured["model_dir"] == str((tmp_path / "asr model").resolve())
    assert captured["kwargs"] == {"device": "cpu", "max_new_tokens": 512}
    assert result["chunks"][0]["text"] == "ok"


# ---------------------------------------------------------------------------
# Alignment stage
# ---------------------------------------------------------------------------


def test_execute_align_stage_returns_global_units_and_recovery_metadata(tmp_path):
    pcm = _pcm(tmp_path, total=5000)
    request = make_align_request(
        pcm,
        component_id="aligner-test",
        adapter="qwen3_forced_aligner",
        model_dir=tmp_path / "aligner model",
        chunks=[
            AlignChunkInput(
                index=0,
                start_sample=1000,
                end_sample=3000,
                text="你好世界",
                language="Chinese",
                vad_segments=((0, 1000), (1000, 2000)),
            )
        ],
    )
    aligner = FakeAligner(responses=[valid_units("你好世界", start=0, end=2000)])
    statuses: list[dict] = []
    result = execute_align_stage(
        request,
        aligner_factory=lambda c, o: aligner,
        status_callback=statuses.append,
    )
    assert result["stage"] == "align"
    assert result["component_id"] == "aligner-test"
    chunk = result["chunks"][0]
    assert chunk["index"] == 0
    assert chunk["start_sample"] == 1000 and chunk["end_sample"] == 3000
    assert chunk["language_used"] == "Chinese"
    assert chunk["mode"] == "direct" and chunk["attempts"] == 1
    assert "infer_s" in chunk
    units = result["chunks"][0]["units"]
    assert len(units) == 4
    # Local samples were mapped to global samples by adding chunk start 1000.
    assert [(u["text"], u["char_start"], u["char_end"], u["start_sample"], u["end_sample"]) for u in units] == [
        ("你", 0, 1, 1000, 1500),
        ("好", 1, 2, 1500, 2000),
        ("世", 2, 3, 2000, 2500),
        ("界", 3, 4, 2500, 3000),
    ]
    # Validate by converting back to chunk-local coordinates.
    local_units = [
        AlignedUnit(
            text=u["text"],
            char_start=u["char_start"],
            char_end=u["char_end"],
            start_sample=u["start_sample"] - 1000,
            end_sample=u["end_sample"] - 1000,
            confidence=u["confidence"],
        )
        for u in units
    ]
    assert validate_alignment(local_units, "你好世界", 2000).covered_kept_chars == 4
    assert aligner.load_calls == 1
    assert aligner.calls[0]["text"] == "你好世界"
    assert aligner.calls[0]["length"] == 2000
    metrics = result["metrics"]
    assert metrics["stage"] == "align"
    assert metrics["chunk_count"] == 1
    assert metrics["recovery_modes"] == {"direct": 1}
    assert statuses[0]["phase"] == "loading" and statuses[-1]["phase"] == "done"


def test_execute_align_stage_with_recovery_vad_and_sentence(tmp_path):
    pcm = _pcm(tmp_path, total=4000)

    def overlap_handler(length, text, char_offset=0):
        from tests.adapters.test_recovery import overlapping_units

        return overlapping_units(text, start=0, end=length, char_offset=char_offset)

    # VAD split recovery: whole fails overlap, segments succeed.
    request = _align_request(
        tmp_path,
        pcm,
        chunks=[
            AlignChunkInput(
                0,
                0,
                2000,
                "你好世界",
                "Chinese",
                ((0, 1000), (1000, 2000)),
            )
        ],
    )
    aligner = FakeAligner(
        responses=[
            overlap_handler(2000, "你好世界"),
            lambda length, text: valid_units(text, start=0, end=length),
            lambda length, text: valid_units(text, start=0, end=length),
        ]
    )
    result = execute_align_stage(request, aligner_factory=lambda c, o: aligner)
    chunk = result["chunks"][0]
    assert chunk["mode"] == "vad_split"
    assert chunk["attempts"] == 2
    assert [u["text"] for u in chunk["units"]] == ["你", "好", "世", "界"]
    assert [u["start_sample"] for u in chunk["units"]] == [0, 500, 1000, 1500]

    # Sentence recovery: VAD split raises, sentence split succeeds.
    request2 = make_align_request(
        pcm,
        component_id="a",
        adapter="qwen3_forced_aligner",
        model_dir=tmp_path / "m",
        chunks=[AlignChunkInput(1, 0, 2000, "你好。世界！", "Chinese", ((0, 1000), (1000, 2000)))],
    )
    aligner2 = FakeAligner(
        responses=[
            overlap_handler(2000, "你好。世界！"),
            AlignmentError("VAD retry failed"),
            lambda length, text: valid_units(text, start=0, end=length),
            lambda length, text: valid_units(text, start=0, end=length),
        ]
    )
    result2 = execute_align_stage(request2, aligner_factory=lambda c, o: aligner2)
    chunk2 = result2["chunks"][0]
    assert chunk2["index"] == 1
    assert chunk2["mode"] == "sentence_split"
    assert chunk2["attempts"] == 3
    assert [(u["text"], u["char_start"], u["char_end"], u["start_sample"], u["end_sample"]) for u in chunk2["units"]] == [
        ("你", 0, 1, 0, 500),
        ("好", 1, 2, 500, 1000),
        ("世", 3, 4, 1000, 1500),
        ("界", 4, 5, 1500, 2000),
    ]


def test_execute_align_stage_empty_text_and_errors(tmp_path):
    pcm = _pcm(tmp_path, total=2000)
    request = make_align_request(
        pcm,
        component_id="a",
        adapter="qwen3_forced_aligner",
        model_dir=tmp_path / "m",
        chunks=[
            AlignChunkInput(0, 0, 1000, "，。！", "Chinese"),
            AlignChunkInput(1, 1000, 2000, "你好", "Chinese"),
        ],
    )
    aligner = FakeAligner(responses=[valid_units("你好", start=0, end=1000)])
    result = execute_align_stage(request, aligner_factory=lambda c, o: aligner)
    chunks = result["chunks"]
    assert chunks[0]["units"] == []
    assert chunks[0]["mode"] == "empty" and chunks[0]["attempts"] == 0
    assert chunks[0]["language_used"] == ""
    assert chunks[1]["mode"] == "direct"
    # Empty chunk never calls the aligner; second call is chunk 1.
    assert len(aligner.calls) == 1
    assert aligner.calls[0]["text"] == "你好"
    assert result["metrics"]["recovery_modes"] == {"empty": 1, "direct": 1}

    # Alignment failure exhausted -> AlignmentError naming the chunk.
    failing = FakeAligner(
        responses=[
            RuntimeError("bad alignment"),
        ]
    )
    bad_request = _align_request(tmp_path, pcm, chunks=[AlignChunkInput(4, 0, 2000, "你好世界", "Chinese")])
    with pytest.raises(AlignmentError, match="分块 4 对齐失败"):
        execute_align_stage(bad_request, aligner_factory=lambda c, o: failing)

    # OOM during alignment loading is translated with the suggestion.
    oom_load = FakeAligner(load_error=RuntimeError("CUDA out of memory"))
    with pytest.raises(ModelOutOfMemoryError):
        execute_align_stage(bad_request, aligner_factory=lambda c, o: oom_load)

    # Unknown text / vad segment validation errors are request errors.
    bad_vad = _align_request(tmp_path, pcm, chunks=[AlignChunkInput(0, 0, 2000, "你好", "Chinese")])
    bad_vad["chunks"][0]["vad_segments"] = [[0, 9999]]
    with pytest.raises(ValueError, match="vad_segments 区间无效"):
        execute_align_stage(bad_vad, aligner_factory=lambda c, o: FakeAligner())

    # Cancellation propagates unchanged from the aligner / loader.
    from voice2srt.core.errors import ProcessingCancelled

    cancelled = FakeAligner(responses=[ProcessingCancelled("已取消对齐")])
    with pytest.raises(ProcessingCancelled):
        execute_align_stage(bad_request, aligner_factory=lambda c, o: cancelled)
    cancelled_load = FakeAligner(load_error=ProcessingCancelled("已取消加载"))
    with pytest.raises(ProcessingCancelled):
        execute_align_stage(bad_request, aligner_factory=lambda c, o: cancelled_load)


def test_stage_cli_writes_result_error_and_status_files(tmp_path):
    pcm = _pcm(tmp_path, total=1000)
    request = _asr_request(tmp_path, pcm, end=1000)

    def fake_execute(request_payload, *, status_callback=None):
        if status_callback:
            status_callback({"phase": "running", "current": 1, "total": 1, "message": "ok"})
        if request_payload.get("options", {}).get("force_error"):
            raise RuntimeError("boom")
        return {"schema_version": 1, "stage": "asr", "chunks": [], "metrics": {}}

    request_path = tmp_path / "request.json"
    result_path = tmp_path / "result.json"
    error_path = tmp_path / "error.json"
    status_path = tmp_path / "status.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    argv = [
        "--request",
        str(request_path),
        "--result",
        str(result_path),
        "--error",
        str(error_path),
        "--status",
        str(status_path),
    ]
    from voice2srt.workers.stage_common import stage_cli_main

    code = stage_cli_main("asr", fake_execute, action="语音识别", argv=argv)
    assert code == 0
    assert read_json_file(result_path)["stage"] == "asr"
    assert not error_path.exists()
    status = read_json_file(status_path)
    assert status["phase"] == "running" and status["stage"] == "asr"

    # Error path writes structured error payload and exits 1.
    request["options"]["force_error"] = True
    request_path.write_text(json.dumps(request), encoding="utf-8")
    result_path.unlink()
    code2 = stage_cli_main("asr", fake_execute, action="语音识别", argv=argv)
    assert code2 == 1
    error = read_json_file(error_path)
    assert error["error"]["type"] == "ModelInferenceError"
    assert "boom" in error["error"]["message"]
    assert not result_path.exists()
    assert read_json_file(status_path)["phase"] == "error"

    # Bad request file -> error file too.
    request_path.write_text("{not json", encoding="utf-8")
    code3 = stage_cli_main("asr", fake_execute, action="语音识别", argv=argv)
    assert code3 == 1
    assert read_json_file(error_path)["error"]["type"] == "ModelInferenceError"

    # write_status with None is a harmless no-op.
    write_status(None, {"phase": "x"})
