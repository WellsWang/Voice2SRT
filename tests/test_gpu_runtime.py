from __future__ import annotations

from pathlib import Path

import pytest

import voice2srt.gpu_runtime as gpu_runtime
from voice2srt.config import AppConfig, load_app_config
from voice2srt.core.errors import GpuRuntimeError
from voice2srt.gpu_runtime import (
    MANIFEST_FILENAME,
    REQUIRED_EXTERNAL_DLLS,
    RUNTIME_ENV_VAR,
    RUNTIME_ID,
    configure_cuda_runtime,
    detect_cuda_runtime,
)

pytestmark = pytest.mark.unit


def _make_dlls(directory: Path, names=REQUIRED_EXTERNAL_DLLS) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"dll")


def test_bundled_runtime_is_detected(tmp_path, monkeypatch):
    torch_lib = tmp_path / "torch" / "lib"
    _make_dlls(torch_lib)
    monkeypatch.setattr(gpu_runtime, "torch_lib_dir", lambda: torch_lib)
    status = detect_cuda_runtime()
    assert status.ready is True
    assert status.source == "bundled"
    assert status.runtime_dirs == (torch_lib,)


def test_external_runtime_from_configured_dir_registers_dirs(tmp_path, monkeypatch):
    empty_torch_lib = tmp_path / "torch" / "lib"
    empty_torch_lib.mkdir(parents=True)
    runtime = tmp_path / "cuda-runtime"
    _make_dlls(runtime)
    monkeypatch.setattr(gpu_runtime, "torch_lib_dir", lambda: empty_torch_lib)
    monkeypatch.delenv(RUNTIME_ENV_VAR, raising=False)
    registered: list[str] = []
    monkeypatch.setattr(gpu_runtime, "register_external_cuda_dirs", lambda dirs: registered.append(str(dirs[0])))
    status = configure_cuda_runtime(str(runtime), driver_check=lambda: True)
    assert status.ready is True
    assert status.source == "external"
    assert status.runtime_dirs == (runtime.resolve(),)
    assert registered == [str(runtime.resolve())]


def test_external_runtime_from_env_and_manifest_validation(tmp_path, monkeypatch):
    empty_torch_lib = tmp_path / "torch" / "lib"
    empty_torch_lib.mkdir(parents=True)
    runtime = tmp_path / "runtime-pack"
    _make_dlls(runtime)
    manifest = {
        "schema_version": 1,
        "runtime_id": RUNTIME_ID,
        "files": [{"name": name, "size": 3} for name in REQUIRED_EXTERNAL_DLLS],
    }
    (runtime / MANIFEST_FILENAME).write_text(__import__("json").dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(gpu_runtime, "torch_lib_dir", lambda: empty_torch_lib)
    monkeypatch.setenv(RUNTIME_ENV_VAR, str(runtime))
    status = detect_cuda_runtime(driver_check=lambda: True)
    assert status.ready is True
    assert status.source == "external"

    # Wrong manifest version is rejected with a readable reason.
    manifest["runtime_id"] = "cuda13"
    (runtime / MANIFEST_FILENAME).write_text(__import__("json").dumps(manifest), encoding="utf-8")
    bad = detect_cuda_runtime(driver_check=lambda: True)
    assert bad.ready is False
    assert "运行库版本不匹配" in bad.message or "运行库版本不匹配" in bad.message


def test_missing_runtime_message_lists_install_guidance(tmp_path, monkeypatch):
    empty_torch_lib = tmp_path / "torch" / "lib"
    empty_torch_lib.mkdir(parents=True)
    monkeypatch.setattr(gpu_runtime, "torch_lib_dir", lambda: empty_torch_lib)
    monkeypatch.delenv(RUNTIME_ENV_VAR, raising=False)
    monkeypatch.setattr(gpu_runtime, "candidate_runtime_groups", lambda configured_dir=None: [])
    status = detect_cuda_runtime(driver_check=lambda: True)
    assert status.ready is False
    assert status.source == "missing"
    assert "CUDA 12.8" in status.message
    assert "cuDNN 9" in status.message
    assert "Voice2SRT-GPU-Runtime-CUDA12.8-cuDNN9" in status.message
    assert "cuda_runtime_dir" in status.message
    assert status.missing_dlls == REQUIRED_EXTERNAL_DLLS


def test_driver_missing_is_reported(tmp_path, monkeypatch):
    empty_torch_lib = tmp_path / "torch" / "lib"
    empty_torch_lib.mkdir(parents=True)
    monkeypatch.setattr(gpu_runtime, "torch_lib_dir", lambda: empty_torch_lib)
    monkeypatch.delenv(RUNTIME_ENV_VAR, raising=False)
    monkeypatch.setattr(gpu_runtime, "candidate_runtime_groups", lambda configured_dir=None: [])
    status = detect_cuda_runtime(driver_check=lambda: False)
    assert status.ready is False
    assert status.source == "driver_missing"
    assert status.driver_available is False
    assert "NVIDIA" in status.message and "驱动" in status.message


def test_config_loads_cuda_runtime_dir(tmp_path):
    settings = tmp_path / "settings.toml"
    settings.write_text('cuda_runtime_dir = "D:\\\\GPU\\\\runtime"\n', encoding="utf-8")
    cfg = load_app_config(settings, env={"APPDATA": str(tmp_path / "app"), "LOCALAPPDATA": str(tmp_path / "local")})
    assert cfg.cuda_runtime_dir == r"D:\GPU\runtime"
    assert AppConfig(paths=cfg.paths).cuda_runtime_dir == ""


def test_pipeline_fails_fast_with_readable_error_when_gpu_runtime_missing(tmp_path, monkeypatch):
    from tests.pipeline.test_pipeline import _run
    from voice2srt.gpu_runtime import CudaRuntimeStatus

    def fake_configure(configured_dir=None, **kwargs):
        return CudaRuntimeStatus(ready=False, source="missing", message="缺少 GPU 运行库：需要 CUDA 12.8 + cuDNN 9.10.x")

    monkeypatch.setattr("voice2srt.pipeline.configure_cuda_runtime", fake_configure)
    paths = tmp_path / "job"
    with pytest.raises(GpuRuntimeError, match="CUDA 12.8"):
        _run(paths)
    assert not (paths / "audio.srt").exists()
    if (paths / "temp").exists():
        assert list((paths / "temp").glob("voice2srt-*")) == []
