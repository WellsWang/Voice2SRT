from __future__ import annotations

import os

import numpy as np
import pytest

from voice2srt.align.qwen3 import Qwen3ForcedAlignerAdapter, seconds_to_samples
from voice2srt.align.recovery import align_with_recovery
from voice2srt.asr.qwen3 import Qwen3AsrAdapter
from voice2srt.core.errors import (
    AlignmentError,
    ModelInferenceError,
    ModelLoadError,
    ModelOutOfMemoryError,
)
from voice2srt.core.models import RawTranscript
from voice2srt.inference_runtime import (
    OFFLINE_ENVIRONMENT,
    apply_offline_environment,
    is_oom_error,
    oom_message,
    translate_inference_exception,
)
from voice2srt.models.adapters import create_aligner_adapter, create_asr_adapter
from tests.adapters.helpers import (
    FakeAlignerLoader,
    FakeAlignerWrapper,
    FakeAlignItem,
    FakeAsrLoader,
    FakeAsrWrapper,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------


def test_apply_offline_environment_force_and_fill_modes():
    env = {"HF_HUB_OFFLINE": "0", "CUSTOM": "x"}
    applied = apply_offline_environment(env)
    assert applied == OFFLINE_ENVIRONMENT
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_DATASETS_OFFLINE"] == "1"
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["CUSTOM"] == "x"

    env2 = {"HF_HUB_OFFLINE": "0"}
    apply_offline_environment(env2, force=False)
    assert env2["HF_HUB_OFFLINE"] == "0"
    assert env2["TRANSFORMERS_OFFLINE"] == "1"

    env3 = {}
    apply_offline_environment(env3)
    assert env3 == OFFLINE_ENVIRONMENT
    # Real os.environ is also forced by adapter constructors/stage imports.
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_oom_detection_and_error_translation():
    for message in (
        "CUDA out of memory. Tried to allocate 2.00 GiB",
        "torch.cuda.OutOfMemoryError: CUDA out of memory",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "CUDA error: out of memory",
        "显存不足",
    ):
        assert is_oom_error(RuntimeError(message)) is True
        translated = translate_inference_exception(RuntimeError(message), action="语音识别", model_label="Qwen3")
        assert isinstance(translated, ModelOutOfMemoryError)
        assert "显存不足" in str(translated)
        assert "改用更轻量的本地模型" in str(translated)
        assert "CPU 模式" in str(translated)
        assert "Qwen3" in str(translated)

    assert is_oom_error("something else") is False
    plain = translate_inference_exception(ValueError("bad input"), action="强制对齐")
    assert type(plain).__name__ == "ModelInferenceError"
    assert "强制对齐失败：bad input" in str(plain)
    oom = ModelOutOfMemoryError("already translated")
    assert translate_inference_exception(oom, action="x") is oom
    assert "CPU 模式" in oom_message("加载识别模型", "model")
    assert "改用更轻量的本地模型" in oom_message("加载识别模型", "model")


# ---------------------------------------------------------------------------
# Qwen3-ASR adapter
# ---------------------------------------------------------------------------


def test_asr_adapter_loads_local_dir_offline_deterministic_and_transcribes(tmp_path, monkeypatch):
    model_dir = tmp_path / "Qwen3-ASR-0.6B"
    model_dir.mkdir()
    # Clear offline env to verify adapter forces it before loading.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    wrapper = FakeAsrWrapper([("你好，世界！", "Chinese"), ("", "")])
    loader = FakeAsrLoader(wrapper)
    adapter = Qwen3AsrAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        max_new_tokens=128,
        model_loader=loader,
    )
    # Environment is forced at adapter construction too.
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert adapter.is_loaded is False
    assert adapter.name() == "qwen3_asr:Qwen3-ASR-0.6B"

    audio = np.ones(1600, dtype=np.float32) * 0.25
    transcript = adapter.transcribe(audio, 16000)
    assert transcript == RawTranscript(text="你好，世界！", language="Chinese")
    assert adapter.is_loaded is True
    assert len(loader.calls) == 1
    call = loader.calls[0]
    assert call["model_dir"] == model_dir.resolve()
    assert call["device"] == "cpu"
    assert str(call["dtype"]).endswith("float32")
    assert call["max_new_tokens"] == 128
    # Deterministic decoding forced on the loaded model and eval() called.
    assert wrapper.model.generation_config.do_sample is False
    assert wrapper.model.eval_called is True
    # transcribe called with 16 kHz tuple, no forced language, no timestamps.
    assert len(wrapper.calls) == 1
    assert wrapper.calls[0]["samples"] == 1600
    assert wrapper.calls[0]["sample_rate"] == 16000
    assert wrapper.calls[0]["language"] is None
    assert wrapper.calls[0]["return_time_stamps"] is False
    assert adapter.metrics()["device"] == "cpu"
    assert adapter.metrics()["dtype"] == "float32"

    # Model is loaded once; second call returns empty transcript without crashing.
    empty = adapter.transcribe(np.zeros(512, dtype=np.float32), 16000)
    assert empty == RawTranscript(text="", language="")
    assert len(loader.calls) == 1
    # Empty audio does not load or call the model.
    adapter.unload()
    assert adapter.is_loaded is False
    assert adapter.transcribe(np.zeros(0, dtype=np.float32), 16000) == RawTranscript("", "")
    assert adapter.is_loaded is False


def test_asr_adapter_errors_are_translated(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    loader = FakeAsrLoader()
    adapter = Qwen3AsrAdapter(model_dir, device="cpu", dtype="float32", model_loader=loader)

    with pytest.raises(ValueError, match="16000"):
        adapter.transcribe(np.zeros(10, dtype=np.float32), 8000)
    with pytest.raises(ValueError, match="一维"):
        adapter.transcribe(np.zeros((2, 10), dtype=np.float32), 16000)

    missing = Qwen3AsrAdapter(tmp_path / "missing", device="cpu", dtype="float32", model_loader=loader)
    with pytest.raises(ModelLoadError, match="目录不存在"):
        missing.load()

    loader.error = RuntimeError("CUDA out of memory")
    with pytest.raises(ModelOutOfMemoryError) as excinfo:
        adapter.load()
    assert "改用更轻量的本地模型" in str(excinfo.value)

    loader2 = FakeAsrLoader(FakeAsrWrapper(error=RuntimeError("decoder crash")))
    adapter2 = Qwen3AsrAdapter(model_dir, device="cpu", dtype="float32", model_loader=loader2)
    with pytest.raises(Exception, match="语音识别失败：decoder crash"):
        adapter2.transcribe(np.zeros(100, dtype=np.float32), 16000)

    loader3 = FakeAsrLoader(FakeAsrWrapper(error=RuntimeError("CUDA out of memory")))
    adapter3 = Qwen3AsrAdapter(model_dir, device="cpu", dtype="float32", model_loader=loader3)
    with pytest.raises(ModelOutOfMemoryError):
        adapter3.transcribe(np.zeros(100, dtype=np.float32), 16000)


def test_asr_adapter_invalid_dtype_and_no_results(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    adapter = Qwen3AsrAdapter(
        model_dir,
        device="cpu",
        dtype="not_a_dtype",
        model_loader=FakeAsrLoader(),
    )
    with pytest.raises(ModelInferenceError, match="加载识别模型失败"):
        adapter.load()

    class EmptyResultsWrapper(FakeAsrWrapper):
        def transcribe(self, *, audio, language=None, return_time_stamps=False):
            return []

    adapter2 = Qwen3AsrAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAsrLoader(EmptyResultsWrapper()),
    )
    assert adapter2.transcribe(np.zeros(10, dtype=np.float32), 16000) == RawTranscript("", "")


# ---------------------------------------------------------------------------
# Qwen3 forced aligner adapter
# ---------------------------------------------------------------------------


def test_seconds_to_samples_rounding():
    assert seconds_to_samples(0.0) == 0
    assert seconds_to_samples(1.0) == 16000
    assert seconds_to_samples(0.160) == 2560
    assert seconds_to_samples(0.00003125) == 1  # half sample rounds up
    assert seconds_to_samples(-0.001) == -16
    with pytest.raises(AlignmentError):
        seconds_to_samples(float("nan"))
    with pytest.raises(AlignmentError):
        seconds_to_samples(float("inf"))


def test_aligner_adapter_maps_tokens_chars_and_samples(tmp_path):
    model_dir = tmp_path / "Qwen3-ForcedAligner-0.6B"
    model_dir.mkdir()

    def handler(array, text, language, call_index):
        return [
            FakeAlignItem("你", 0.0, 0.16),
            FakeAlignItem("好", 0.16, 0.16),  # zero duration allowed
            FakeAlignItem("世界", 0.32, 0.80, confidence=0.95),
        ]

    wrapper = FakeAlignerWrapper(handler)
    loader = FakeAlignerLoader(wrapper)
    adapter = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=loader,
    )
    assert adapter.name() == "qwen3_forced_aligner:Qwen3-ForcedAligner-0.6B"
    audio = np.zeros(16000, dtype=np.float32)
    text = "你好，世界！"
    units = adapter.align(audio, text, "Chinese,English")
    assert [(u.text, u.char_start, u.char_end, u.start_sample, u.end_sample) for u in units] == [
        ("你", 0, 1, 0, 2560),
        ("好", 1, 2, 2560, 2560),
        ("世界", 3, 5, 5120, 12800),
    ]
    assert units[2].confidence == pytest.approx(0.95)
    # Adapter chose Chinese because text contains Han characters.
    assert len(wrapper.calls) == 1
    assert wrapper.calls[0]["language"] == "Chinese"
    assert wrapper.calls[0]["text"] == text
    assert wrapper.calls[0]["sample_rate"] == 16000
    assert adapter.is_loaded is True
    assert wrapper.model.eval_called is True
    # The produced units pass alignment validation end-to-end.
    from voice2srt.align.validation import validate_alignment

    report = validate_alignment(units, text, len(audio))
    assert report.unit_count == 3
    assert report.covered_kept_chars == 4
    assert report.kept_chars == 4

    # Empty text returns [] without loading; pure English selects English.
    adapter.unload()
    assert adapter.align(audio, "，。！", "Chinese") == []
    assert adapter.is_loaded is False
    adapter2 = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(
            FakeAlignerWrapper(lambda a, t, l, i: [FakeAlignItem("Hello", 0.0, 0.5), FakeAlignItem("world", 0.5, 1.0)])
        ),
    )
    units_en = adapter2.align(audio, "Hello world.", "Chinese")
    assert [u.text for u in units_en] == ["Hello", "world"]
    assert adapter2._model is not None
    assert wrapper_calls_language(adapter2) == "English"


def wrapper_calls_language(adapter: Qwen3ForcedAlignerAdapter) -> str:
    return adapter._model.calls[-1]["language"]  # type: ignore[union-attr]


def test_aligner_adapter_errors(tmp_path):
    model_dir = tmp_path / "aligner"
    model_dir.mkdir()
    missing = Qwen3ForcedAlignerAdapter(tmp_path / "missing", device="cpu", dtype="float32")
    with pytest.raises(ModelLoadError, match="目录不存在"):
        missing.load()

    # Mapping mismatch becomes AlignmentError.
    mismatch = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(
            FakeAlignerWrapper(lambda a, t, l, i: [FakeAlignItem("你", 0.0, 0.1)])
        ),
    )
    with pytest.raises(AlignmentError):
        mismatch.align(np.zeros(1600, dtype=np.float32), "我好", "Chinese")

    # Negative/reversed times rejected.
    negative = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(
            FakeAlignerWrapper(lambda a, t, l, i: [FakeAlignItem("你", 0.2, 0.1)])
        ),
    )
    with pytest.raises(AlignmentError, match="时间范围无效"):
        negative.align(np.zeros(1600, dtype=np.float32), "你", "Chinese")

    reversed_neg = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(
            FakeAlignerWrapper(lambda a, t, l, i: [FakeAlignItem("你", -0.1, 0.1)])
        ),
    )
    with pytest.raises(AlignmentError, match="时间范围无效"):
        reversed_neg.align(np.zeros(1600, dtype=np.float32), "你", "Chinese")

    # Missing time fields.
    class NoTimeItem:
        text = "你"

    no_time = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(FakeAlignerWrapper(lambda a, t, l, i: [NoTimeItem()])),
    )
    with pytest.raises(AlignmentError, match="缺少起止时间"):
        no_time.align(np.zeros(1600, dtype=np.float32), "你", "Chinese")

    # Generic inference failure translated, OOM specifically translated.
    failing = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(FakeAlignerWrapper(error=RuntimeError("boom"))),
    )
    with pytest.raises(Exception, match="强制对齐失败：boom"):
        failing.align(np.zeros(1600, dtype=np.float32), "你", "Chinese")
    oom = Qwen3ForcedAlignerAdapter(
        model_dir,
        device="cpu",
        dtype="float32",
        model_loader=FakeAlignerLoader(FakeAlignerWrapper(error=RuntimeError("CUDA out of memory"))),
    )
    with pytest.raises(ModelOutOfMemoryError):
        oom.align(np.zeros(1600, dtype=np.float32), "你", "Chinese")


def test_adapter_factory_creates_unloaded_adapters_and_rejects_unknown(tmp_path):
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    asr = create_asr_adapter("qwen3_asr", model_dir, device="cpu", dtype="float32")
    aligner = create_aligner_adapter("qwen3_forced_aligner", model_dir, device="cpu", dtype="float32")
    assert isinstance(asr, Qwen3AsrAdapter) and asr.is_loaded is False
    assert isinstance(aligner, Qwen3ForcedAlignerAdapter) and aligner.is_loaded is False
    with pytest.raises(ModelLoadError, match="未知的 ASR 适配器"):
        create_asr_adapter("unknown", model_dir)
    with pytest.raises(ModelLoadError, match="未知的对齐适配器"):
        create_aligner_adapter("unknown", model_dir)
