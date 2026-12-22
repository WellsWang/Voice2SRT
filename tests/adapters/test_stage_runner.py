from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import voice2srt.workers.stage_runner as stage_runner_module
from voice2srt.core.errors import (
    AlignmentError,
    ModelInferenceError,
    ModelLoadError,
    ModelNotFoundError,
    ModelOutOfMemoryError,
    ProcessingCancelled,
)
from voice2srt.workers.contracts import AsrChunkInput, make_asr_request
from voice2srt.workers.model_binding import bind_model
from voice2srt.workers.stage_common import read_json_file, write_json_atomic
from voice2srt.workers.stage_runner import (
    StageRunner,
    classify_process_failure,
    exception_from_stage_error,
    run_stage_process,
)
from tests.adapters.helpers import write_f32_pcm
from tests.models.helpers import make_paths

pytestmark = pytest.mark.unit


def _pcm(tmp_path: Path, total: int = 4800) -> Path:
    return write_f32_pcm(tmp_path / "audio.f32", np.zeros(total, dtype=np.float32))


class FakeProc:
    """Fake Popen used to drive run_stage_process deterministically."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.poll_calls = 0
        self.waits = 0
        self.completed = False
        self.args = None
        self.kwargs = None

    def poll(self):
        self.poll_calls += 1
        if self.returncode is not None:
            return self.returncode
        if self.completed:
            return self.returncode
        result = self.behavior(self, self.poll_calls)
        if result is not None:
            self.returncode = result
            self.completed = True
            return result
        return None

    def terminate(self):
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15
            self.completed = True

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.completed = True

    def wait(self, timeout=None):
        self.waits += 1
        return self.returncode if self.returncode is not None else -15


def _install_fake_popen(monkeypatch, behavior, holder: list | None = None):
    def fake_popen(command, **kwargs):
        proc = FakeProc(behavior)
        proc.args = command
        proc.kwargs = kwargs
        if holder is not None:
            holder.append(proc)
        return proc

    monkeypatch.setattr(stage_runner_module.subprocess, "Popen", fake_popen)


def test_exception_from_stage_error_maps_types():
    cases = [
        ("ModelOutOfMemoryError", ModelOutOfMemoryError),
        ("ModelLoadError", ModelLoadError),
        ("ModelInferenceError", ModelInferenceError),
        ("AlignmentError", AlignmentError),
        ("AlignmentValidationError", AlignmentError),
        ("ProcessingCancelled", ProcessingCancelled),
    ]
    for type_name, cls in cases:
        exc = exception_from_stage_error(
            {"error": {"type": type_name, "message": "msg"}}, stage="asr"
        )
        assert isinstance(exc, cls), type_name
        assert "msg" in str(exc)
    unknown = exception_from_stage_error(
        {"error": {"type": "WeirdError", "message": "msg"}}, stage="align"
    )
    assert isinstance(unknown, ModelInferenceError)
    assert "强制对齐失败：msg" in str(unknown)
    # OOM message keeps the suggestion.
    oom = exception_from_stage_error(
        {
            "error": {
                "type": "ModelOutOfMemoryError",
                "message": "显存不足：请改用更轻量的本地模型或 CPU 模式",
            }
        },
        stage="asr",
    )
    assert "改用更轻量" in str(oom)
    invalid = exception_from_stage_error({"error": "bad"}, stage="asr")
    assert isinstance(invalid, ModelInferenceError)


def test_classify_process_failure_oom_and_crash():
    oom = classify_process_failure("asr", 1, "torch.cuda.OutOfMemoryError: CUDA out of memory")
    assert isinstance(oom, ModelOutOfMemoryError)
    assert "改用更轻量的本地模型" in str(oom)
    assert "CPU 模式" in str(oom)
    crash = classify_process_failure("align", 3221225477, "Traceback...\nRuntimeError: boom\n")
    assert isinstance(crash, ModelInferenceError)
    assert "强制对齐子进程异常退出（退出码 3221225477）" in str(crash)
    assert "RuntimeError: boom" in str(crash)
    empty = classify_process_failure("asr", 2, "   ")
    assert "无错误输出" in str(empty)
    long = classify_process_failure("asr", 3, "x" * 2000)
    assert len(str(long)) < 1000
    assert str(long).startswith("语音识别子进程异常退出")


def test_run_stage_process_success_polls_status_and_passes_env(tmp_path, monkeypatch):
    pcm = _pcm(tmp_path)
    request = make_asr_request(
        pcm,
        component_id="c",
        adapter="qwen3_asr",
        model_dir=tmp_path / "m",
        chunks=[AsrChunkInput(0, 0, 100)],
    )
    workspace = tmp_path / "ws"
    statuses: list[dict] = []
    holder: list[FakeProc] = []

    def behavior(proc, poll_calls):
        work = workspace
        if poll_calls == 1:
            write_json_atomic(
                work / "asr_status.json",
                {"stage": "asr", "phase": "loading", "current": 0, "total": 1},
            )
            return None
        if poll_calls == 2:
            write_json_atomic(
                work / "asr_status.json",
                {"stage": "asr", "phase": "running", "current": 1, "total": 1},
            )
            return None
        if poll_calls == 3:
            write_json_atomic(
                work / "asr_result.json",
                {
                    "schema_version": 1,
                    "stage": "asr",
                    "chunks": [{"index": 0, "text": "ok", "language": "English"}],
                    "metrics": {"load_s": 0.1},
                },
            )
            return 0
        return 0

    _install_fake_popen(monkeypatch, behavior, holder)
    raw = run_stage_process(
        "asr",
        request,
        workspace,
        env={"PATH": "x"},
        poll_interval=0.001,
        status_callback=statuses.append,
    )
    assert raw["stage"] == "asr"
    assert raw["chunks"][0]["text"] == "ok"
    assert [s["phase"] for s in statuses] == ["loading", "running"]
    proc = holder[0]
    assert proc.terminated is False
    # Command uses the fixed stage module and passes request/result/error/status paths.
    command = proc.args
    assert command[0].endswith("python.exe") or "python" in command[0].lower()
    assert command[1:3] == ["-m", "voice2srt.workers.asr_stage"]
    assert "--request" in command and "--result" in command and "--error" in command and "--status" in command
    # Request was written as JSON; child env forces offline variables and UTF-8.
    written = read_json_file(workspace / "asr_request.json")
    assert written["component"]["id"] == "c"
    child_env = proc.kwargs["env"]
    assert child_env["HF_HUB_OFFLINE"] == "1"
    assert child_env["TRANSFORMERS_OFFLINE"] == "1"
    assert child_env["PYTHONIOENCODING"] == "utf-8"
    assert child_env["PATH"] == "x"
    assert proc.kwargs["stdin"] == stage_runner_module.subprocess.DEVNULL


def test_run_stage_process_error_payload_raises_mapped_exception(tmp_path, monkeypatch):
    request = {"schema_version": 1, "stage": "asr", "chunks": []}
    workspace = tmp_path / "ws"

    def behavior(proc, poll_calls):
        if poll_calls == 1:
            write_json_atomic(
                workspace / "asr_error.json",
                {
                    "schema_version": 1,
                    "stage": "asr",
                    "error": {
                        "type": "ModelOutOfMemoryError",
                        "message": "显存不足：请改用更轻量的本地模型（例如 Qwen3-ASR-0.6B），或使用 CPU 模式。",
                    },
                },
            )
            return 1
        return 1

    _install_fake_popen(monkeypatch, behavior)
    with pytest.raises(ModelOutOfMemoryError) as excinfo:
        run_stage_process("asr", request, workspace, poll_interval=0.001)
    assert "改用更轻量" in str(excinfo.value)


def test_run_stage_process_crash_no_error_file_classifies_stderr(tmp_path, monkeypatch):
    request = {"schema_version": 1, "stage": "align", "chunks": []}
    workspace = tmp_path / "ws"

    def behavior(proc, poll_calls):
        if poll_calls == 1:
            # Simulate stderr written by the child process through the log file handle.
            proc.kwargs["stderr"].write(b"boom traceback line\n")
            proc.kwargs["stderr"].flush()
            return 5
        return 5

    _install_fake_popen(monkeypatch, behavior)
    with pytest.raises(ModelInferenceError) as excinfo:
        run_stage_process("align", request, workspace, poll_interval=0.001)
    assert "强制对齐子进程异常退出（退出码 5）" in str(excinfo.value)
    assert "boom traceback line" in str(excinfo.value)


def test_run_stage_process_oom_stderr_becomes_oom_error(tmp_path, monkeypatch):
    request = {"schema_version": 1, "stage": "asr", "chunks": []}
    workspace = tmp_path / "ws"

    def behavior(proc, poll_calls):
        if poll_calls == 1:
            proc.kwargs["stderr"].write(b"RuntimeError: CUDA out of memory. Tried to allocate\n")
            proc.kwargs["stderr"].flush()
            return 1
        return 1

    _install_fake_popen(monkeypatch, behavior)
    with pytest.raises(ModelOutOfMemoryError, match="改用更轻量的本地模型"):
        run_stage_process("asr", request, workspace, poll_interval=0.001)


def test_run_stage_process_missing_result_or_bad_json(tmp_path, monkeypatch):
    request = {"schema_version": 1, "stage": "asr", "chunks": []}
    workspace = tmp_path / "ws"
    _install_fake_popen(monkeypatch, lambda proc, calls: 0 if calls >= 1 else None)
    with pytest.raises(ModelInferenceError, match="未生成有效结果文件"):
        run_stage_process("asr", request, workspace, poll_interval=0.001)

    def bad_json(proc, poll_calls):
        if poll_calls == 1:
            (workspace / "asr_result.json").write_text("{broken", encoding="utf-8")
            return 0
        return 0

    _install_fake_popen(monkeypatch, bad_json)
    with pytest.raises(ModelInferenceError, match="未生成有效结果文件"):
        run_stage_process("asr", request, workspace, poll_interval=0.001)


def test_run_stage_process_launch_failure_and_invalid_args(tmp_path, monkeypatch):
    def boom(command, **kwargs):
        raise OSError("cannot spawn")

    monkeypatch.setattr(stage_runner_module.subprocess, "Popen", boom)
    with pytest.raises(ModelInferenceError, match="无法启动语音识别子进程"):
        run_stage_process("asr", {"schema_version": 1}, tmp_path / "ws", poll_interval=0.001)
    with pytest.raises(ValueError):
        run_stage_process("unknown", {}, tmp_path / "ws")
    with pytest.raises(ValueError):
        run_stage_process("asr", {}, tmp_path / "ws", poll_interval=0)


def test_run_stage_process_cancel_before_start_and_during(tmp_path, monkeypatch):
    request = {"schema_version": 1, "stage": "asr", "chunks": []}
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ProcessingCancelled, match="已取消语音识别阶段"):
        run_stage_process("asr", request, tmp_path / "ws", cancel_event=cancel)

    cancel2 = threading.Event()
    holder: list[FakeProc] = []

    def behavior(proc, poll_calls):
        if poll_calls == 1:
            cancel2.set()
            return None
        return None

    _install_fake_popen(monkeypatch, behavior, holder)
    with pytest.raises(ProcessingCancelled, match="已取消语音识别阶段"):
        run_stage_process("asr", request, tmp_path / "ws", cancel_event=cancel2, poll_interval=0.001)
    proc = holder[0]
    assert proc.terminated is True
    assert proc.waits >= 1


def test_run_stage_process_timeout_terminates(tmp_path, monkeypatch):
    request = {"schema_version": 1, "stage": "align", "chunks": []}
    holder: list[FakeProc] = []
    _install_fake_popen(monkeypatch, lambda proc, calls: None, holder)
    with pytest.raises(ModelInferenceError, match="阶段超时"):
        run_stage_process("align", request, tmp_path / "ws", timeout=0.02, poll_interval=0.005)
    assert holder[0].terminated is True


def test_stage_runner_parses_typed_asr_and_align_outputs(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    runner = StageRunner(poll_interval=0.001)

    def asr_behavior(proc, poll_calls):
        if poll_calls == 1:
            write_json_atomic(
                workspace / "asr_result.json",
                {
                    "schema_version": 1,
                    "stage": "asr",
                    "chunks": [
                        {"index": 0, "text": "你好", "language": "Chinese"},
                        {"index": 1, "text": "", "language": ""},
                    ],
                    "metrics": {"pid": 1, "load_s": 0.2},
                },
            )
            return 0
        return 0

    _install_fake_popen(monkeypatch, asr_behavior)
    asr_output = runner.run_asr({"schema_version": 1, "stage": "asr"}, workspace)
    assert [(c.index, c.text, c.language) for c in asr_output.chunks] == [
        (0, "你好", "Chinese"),
        (1, "", ""),
    ]
    assert asr_output.metrics["load_s"] == 0.2

    def align_behavior(proc, poll_calls):
        if poll_calls == 1:
            write_json_atomic(
                workspace / "align_result.json",
                {
                    "schema_version": 1,
                    "stage": "align",
                    "chunks": [
                        {
                            "index": 0,
                            "language_used": "Chinese",
                            "mode": "vad_split",
                            "attempts": 2,
                            "units": [
                                {
                                    "text": "你",
                                    "char_start": 0,
                                    "char_end": 1,
                                    "start_sample": 1000,
                                    "end_sample": 1500,
                                    "confidence": None,
                                },
                                {
                                    "text": "好",
                                    "char_start": 1,
                                    "char_end": 2,
                                    "start_sample": 1500,
                                    "end_sample": 1500,
                                    "confidence": 0.8,
                                },
                            ],
                        }
                    ],
                    "metrics": {"recovery_modes": {"vad_split": 1}},
                },
            )
            return 0
        return 0

    _install_fake_popen(monkeypatch, align_behavior)
    align_output = runner.run_align({"schema_version": 1, "stage": "align"}, workspace)
    chunk = align_output.chunks[0]
    assert chunk.index == 0
    assert chunk.language_used == "Chinese"
    assert chunk.mode == "vad_split" and chunk.attempts == 2
    assert [(u.text, u.char_start, u.char_end, u.start_sample, u.end_sample) for u in chunk.units] == [
        ("你", 0, 1, 1000, 1500),
        ("好", 1, 2, 1500, 1500),
    ]
    assert chunk.units[1].confidence == pytest.approx(0.8)
    assert align_output.metrics["recovery_modes"] == {"vad_split": 1}


def test_stage_runner_rejects_malformed_outputs(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    runner = StageRunner(poll_interval=0.001)

    def bad_asr(proc, poll_calls):
        if poll_calls == 1:
            write_json_atomic(workspace / "asr_result.json", {"chunks": "not-a-list"})
            return 0
        return 0

    _install_fake_popen(monkeypatch, bad_asr)
    with pytest.raises(ModelInferenceError, match="识别子进程结果格式无效"):
        runner.run_asr({"schema_version": 1, "stage": "asr"}, workspace)

    def bad_align(proc, poll_calls):
        if poll_calls == 1:
            write_json_atomic(
                workspace / "align_result.json",
                {
                    "chunks": [
                        {
                            "index": 0,
                            "units": [
                                {
                                    "text": "",
                                    "char_start": 0,
                                    "char_end": 1,
                                    "start_sample": 0,
                                    "end_sample": 10,
                                }
                            ],
                        }
                    ]
                },
            )
            return 0
        return 0

    _install_fake_popen(monkeypatch, bad_align)
    with pytest.raises(ModelInferenceError, match="对齐子进程结果中的对齐单元无效"):
        runner.run_align({"schema_version": 1, "stage": "align"}, workspace)


def test_real_stage_subprocess_reports_missing_model_dir_as_load_error(tmp_path):
    """Launch the real stage CLI (no GPU/weights needed): missing dir -> ModelLoadError."""
    pcm = _pcm(tmp_path, total=1000)
    requests = [
        (
            "asr",
            make_asr_request(
                pcm,
                component_id="missing-asr",
                adapter="qwen3_asr",
                model_dir=tmp_path / "nonexistent-asr",
                chunks=[AsrChunkInput(0, 0, 1000)],
                device="cpu",
            ),
            ModelLoadError,
            "ASR 模型目录不存在",
        ),
        (
            "align",
            {
                "schema_version": 1,
                "stage": "align",
                "pcm_path": str(pcm),
                "sample_rate": 16000,
                "component": {
                    "id": "missing-aligner",
                    "adapter": "qwen3_forced_aligner",
                    "model_dir": str((tmp_path / "nonexistent-aligner").resolve()),
                },
                "options": {"device": "cpu"},
                "chunks": [
                    {
                        "index": 0,
                        "start_sample": 0,
                        "end_sample": 1000,
                        "text": "你好",
                        "language": "Chinese",
                        "vad_segments": [],
                    }
                ],
            },
            ModelLoadError,
            "对齐模型目录不存在",
        ),
    ]
    runner = StageRunner(poll_interval=0.01)
    for stage, request, expected_cls, expected_text in requests:
        with pytest.raises(expected_cls, match=expected_text):
            if stage == "asr":
                runner.run_asr(request, tmp_path / f"ws-{stage}")
            else:
                runner.run_align(request, tmp_path / f"ws-{stage}")
        # Structured error file was written by the real subprocess.
        error = read_json_file(tmp_path / f"ws-{stage}" / f"{stage}_error.json")
        assert error["error"]["message"]


# ---------------------------------------------------------------------------
# Model binding
# ---------------------------------------------------------------------------


def _make_manager_with_local_06(tmp_path, *, with_aligner=True):
    from voice2srt.models.fakes import FakeInstaller, write_fake_component
    from voice2srt.models.manager import ModelManager

    paths = make_paths(tmp_path)
    manager = ModelManager(paths, installer=FakeInstaller(models_root=paths.models_dir))
    write_fake_component(manager.models_root, manager.snapshot.components["qwen3-asr-0.6b"])
    if with_aligner:
        write_fake_component(manager.models_root, manager.snapshot.components["qwen3-forced-aligner-0.6b"])
    manager.refresh_local()
    return manager


def test_bind_model_resolves_component_directories(tmp_path):
    manager = _make_manager_with_local_06(tmp_path)
    bound = bind_model(manager, "qwen3-asr-0.6b")
    assert bound.model_id == "qwen3-asr-0.6b"
    assert bound.display_name == "Qwen3-ASR-0.6B"
    assert bound.asr.id == "qwen3-asr-0.6b"
    assert bound.asr.adapter == "qwen3_asr"
    assert bound.asr.model_dir == manager.component_status("qwen3-asr-0.6b").path
    assert bound.asr.model_dir.is_dir()
    assert bound.aligner is not None
    assert bound.aligner.id == "qwen3-forced-aligner-0.6b"
    assert bound.aligner.adapter == "qwen3_forced_aligner"
    assert bound.aligner.model_dir == manager.component_status("qwen3-forced-aligner-0.6b").path
    assert [component.id for component in bound.components] == ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"]


def test_bind_model_errors_for_missing_or_disabled(tmp_path):
    from voice2srt.core.errors import ModelNotFoundError

    manager = _make_manager_with_local_06(tmp_path)
    # 1.7B is enabled but not installed locally.
    with pytest.raises(ModelNotFoundError, match="未在本地就绪"):
        bind_model(manager, "qwen3-asr-1.7b")
    with pytest.raises(ModelNotFoundError):
        bind_model(manager, "does-not-exist")

    manager_no_aligner = _make_manager_with_local_06(tmp_path / "second", with_aligner=False)
    with pytest.raises(ModelNotFoundError, match="qwen3-forced-aligner-0.6b"):
        bind_model(manager_no_aligner, "qwen3-asr-0.6b")


def test_bind_model_rejects_bad_component_counts(tmp_path):
    # Fake manager objects to exercise defensive component-shape checks.
    from voice2srt.core.models import ComponentKind, ComponentSpec, ModelSpec

    class Snapshot:
        def get_component(self, component_id):
            return specs[component_id]

    class Status:
        def __init__(self, path):
            self.ready = True
            self.reason = None
            self.path = path

    class FakeManager:
        def __init__(self, components, specs_map):
            self._components = components
            self._statuses = {cid: Status(tmp_path / cid) for cid in components}
            self.snapshot = type("Snap", (), {"get_component": lambda self, cid: specs_map.get(cid)})()
            self._model = ModelSpec("m", "M", tuple(components))
            for cid in components:
                (tmp_path / cid).mkdir(exist_ok=True)

        def get_model(self, model_id):
            return self._model

        def component_status(self, component_id):
            return self._statuses[component_id]

    def spec(cid, kind):
        return ComponentSpec(cid, kind, "qwen3_asr", "v1")

    specs = {
        "a1": spec("a1", ComponentKind.ASR),
        "a2": spec("a2", ComponentKind.ASR),
        "al1": spec("al1", ComponentKind.ALIGNER),
        "al2": spec("al2", ComponentKind.ALIGNER),
    }
    with pytest.raises(ModelLoadError, match="恰好一个 ASR"):
        bind_model(FakeManager(["a1", "a2"], specs), "m")
    with pytest.raises(ModelLoadError, match="最多包含一个对齐组件"):
        bind_model(FakeManager(["a1", "al1", "al2"], specs), "m")
    # Missing component spec / directory errors
    class MissingSpecManager(FakeManager):
        pass

    fake = FakeManager(["a1"], {"a1": specs["a1"]})
    fake._model = ModelSpec("m", "M", ("missing",))
    with pytest.raises(ModelNotFoundError, match="引用的组件不存在"):
        bind_model(fake, "m")
