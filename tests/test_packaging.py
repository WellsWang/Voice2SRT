from __future__ import annotations

import sys
from pathlib import Path

import pytest

import main as main_module
from voice2srt.workers.stage_runner import STAGE_FLAG, build_stage_command

pytestmark = pytest.mark.unit


def test_stage_command_source_mode_uses_python_module():
    command = build_stage_command(
        "asr", "req.json", "res.json", "err.json", "st.json", python_executable="py.exe", frozen=False
    )
    assert command[:3] == ["py.exe", "-m", "voice2srt.workers.asr_stage"]
    assert command[3:] == [
        "--request",
        "req.json",
        "--result",
        "res.json",
        "--error",
        "err.json",
        "--status",
        "st.json",
    ]


def test_stage_command_frozen_mode_dispatches_through_app_executable(monkeypatch):
    monkeypatch.setattr(sys, "executable", r"C:\Apps\Voice2SRT\Voice2SRT.exe")
    command = build_stage_command(
        "align", "req.json", "res.json", "err.json", "st.json", frozen=True
    )
    assert command[:3] == [r"C:\Apps\Voice2SRT\Voice2SRT.exe", STAGE_FLAG, "align"]
    assert "--request" in command and command[command.index("--request") + 1] == "req.json"


def test_stage_command_explicit_python_executable_overrides_frozen_mode():
    command = build_stage_command(
        "asr", "r", "s", "e", "t", python_executable="python.exe", frozen=True
    )
    assert command[:3] == ["python.exe", "-m", "voice2srt.workers.asr_stage"]


def test_main_stage_mode_rejects_missing_or_unknown_stage():
    assert main_module.main(["Voice2SRT.exe", "--voice2srt-stage"]) == 2
    assert main_module.main(["Voice2SRT.exe", "--voice2srt-stage", "unknown"]) == 2


def test_main_smoke_mode_rejects_missing_arguments():
    assert main_module.main(["Voice2SRT.exe", "--voice2srt-smoke", "a.wav"]) == 2


def test_packaged_resources_exist_in_repo():
    root = Path(__file__).resolve().parents[1]
    assert (root / "resources" / "models.default.toml").is_file()
    assert (root / "resources" / "vad" / "silero_vad.onnx").is_file()
