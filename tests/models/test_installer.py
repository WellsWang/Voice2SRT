from __future__ import annotations

import hashlib
import os
import threading
from collections import namedtuple
from pathlib import Path

import pytest

import voice2srt.models.installer as installer_module
from voice2srt.config import DownloadConfig
from voice2srt.core.errors import DownloadCancelled, InsufficientDiskSpaceError, ModelDownloadError
from voice2srt.core.models import ComponentKind, ComponentSpec, SourceSpec
from voice2srt.models.installer import ModelInstaller
from voice2srt.models.manifest import CompleteManifest
from voice2srt.models.sources import HuggingFaceSource, ModelScopeSource

from tests.models.http_fixture import LocalModelServer

pytestmark = pytest.mark.unit

DiskUsage = namedtuple("DiskUsage", "total used free")

MS_REPO = "org/ms-asr"
MS_REV = "ms-rev-a"
HF_REPO = "org/hf-asr"
HF_REV = "hf-rev-a"


@pytest.fixture
def server():
    srv = LocalModelServer()
    try:
        yield srv
    finally:
        srv.close()


def add_files(srv: LocalModelServer, repo: str, revision: str, files: dict[str, bytes | str]) -> dict[str, bytes]:
    return {path: srv.add_file(repo, revision, path, data) for path, data in files.items()}


def make_component(
    component_id: str = "asr-a",
    *,
    version: str = "v1",
    ms: tuple[str, str] | None = (MS_REPO, MS_REV),
    hf: tuple[str, str] | None = (HF_REPO, HF_REV),
    kind: ComponentKind = ComponentKind.ASR,
    adapter: str = "qwen3_asr",
) -> ComponentSpec:
    return ComponentSpec(
        id=component_id,
        kind=kind,
        adapter=adapter,
        version=version,
        modelscope=SourceSpec(*ms) if ms is not None else None,
        huggingface=SourceSpec(*hf) if hf is not None else None,
    )


def make_sources(srv: LocalModelServer, *, ms_lister=None, hf_lister=None):
    return {
        "modelscope": ModelScopeSource(
            srv.base_url, lister=server_lister(ms_lister, srv), timeout=2.0
        ),
        "huggingface": HuggingFaceSource(
            srv.base_url, lister=server_lister(hf_lister, srv), timeout=2.0
        ),
    }


def server_lister(custom, srv: LocalModelServer):
    return custom if custom is not None else srv.lister


def make_installer(
    srv: LocalModelServer,
    models_root: Path,
    *,
    retries: int = 2,
    reserve_mb: int = 0,
    source_order: tuple[str, ...] = ("modelscope", "huggingface"),
    chunk_size: int = 8,
    backoff: float = 0.0,
    sleep=None,
    sources=None,
) -> ModelInstaller:
    sleep_calls: list[float] = []
    kwargs = {}
    if sleep is not None:
        kwargs["sleep"] = sleep
    else:
        kwargs["sleep"] = sleep_calls.append
    installer = ModelInstaller(
        models_root,
        config=DownloadConfig(source_order=source_order, retries_per_source=retries, reserve_mb=reserve_mb),
        sources=sources if sources is not None else make_sources(srv),
        connect_timeout=1.0,
        read_timeout=2.0,
        chunk_size=chunk_size,
        hash_chunk_size=8,
        retry_backoff_s=backoff,
        progress_interval_s=0.0,
        **kwargs,
    )
    installer.sleep_calls = sleep_calls  # type: ignore[attr-defined]
    return installer


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assert_no_staging_files(models_root: Path) -> None:
    staging = models_root / ".staging"
    assert not staging.exists() or list(staging.rglob("*")) == []


# ---------------------------------------------------------------------------
# Planning and happy path
# ---------------------------------------------------------------------------


def test_build_plan_lists_files_without_downloading(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"config.json": b"{}", "sub/data.bin": b"12345"})
    add_files(server, HF_REPO, HF_REV, {"config.json": b'{"hf":true}'})
    installer = make_installer(server, tmp_path / "models")

    plan = installer.build_plan([make_component()])

    assert len(plan.components) == 1
    cp = plan.components[0]
    assert cp.source == "modelscope"
    assert cp.repo == MS_REPO and cp.revision == MS_REV
    assert {f.path for f in cp.files} == {"config.json", "sub/data.bin"}
    assert cp.total_bytes == len(b"{}") + len(b"12345")
    assert plan.total_bytes == cp.total_bytes
    assert server.requests == []
    assert not (tmp_path / "models").exists()


def test_empty_components_is_a_noop(server, tmp_path):
    installer = make_installer(server, tmp_path / "models")
    result = installer.install([])
    assert result.installed == ()
    assert result.total_bytes == 0
    assert server.requests == []


def test_install_modelscope_happy_path_verifies_and_commits(server, tmp_path):
    ms_files = add_files(
        server,
        MS_REPO,
        MS_REV,
        {
            "config.json": b'{"model":"ms"}',
            "sub/data.bin": bytes(range(256)) * 2,
            "empty.txt": b"",
        },
    )
    add_files(server, HF_REPO, HF_REV, {"should-not-be-used.txt": b"hf"})
    models_root = tmp_path / "models"
    installer = make_installer(server, models_root, chunk_size=8)
    component = make_component()
    events = []

    result = installer.install([component], progress_callback=events.append)

    assert len(result.installed) == 1
    installed = result.installed[0]
    final_dir = models_root / component.id / component.version
    assert installed.path == final_dir
    assert installed.component_id == component.id and installed.version == component.version
    assert installed.source == "modelscope" and installed.repo == MS_REPO and installed.revision == MS_REV
    assert result.total_bytes == sum(len(v) for v in ms_files.values())

    for rel, data in ms_files.items():
        target = final_dir.joinpath(*Path(rel).parts)
        assert target.is_file() and target.read_bytes() == data

    manifest = CompleteManifest.read(final_dir / "complete.json")
    assert manifest == installed.manifest
    assert manifest.component_id == "asr-a"
    assert manifest.version == "v1"
    assert manifest.source == "modelscope"
    assert manifest.repo == MS_REPO
    assert manifest.revision == MS_REV
    assert manifest.completed_at.endswith("Z")
    assert {f.path: (f.size, f.sha256) for f in manifest.files} == {
        path: (len(data), sha(data)) for path, data in ms_files.items()
    }
    assert final_dir.joinpath("complete.json").is_file()
    assert not list(final_dir.rglob("*.part"))
    assert no_staging(server, models_root, final_dir)

    # Only ModelScope URLs were requested, with ModelScope's repo/revision.
    assert server.requests
    assert {r.source for r in server.requests} == {"modelscope"}
    assert {(r.repo, r.revision) for r in server.requests} == {(MS_REPO, MS_REV)}
    assert {r.path for r in server.requests} == set(ms_files)

    # Progress: starts at 0, ends at 100% with consistent totals, monotonic.
    assert events
    total = result.total_bytes
    assert events[0].bytes_downloaded == 0
    assert events[0].overall_bytes_downloaded == 0
    assert all(e.bytes_total == total and e.overall_bytes_total == total for e in events)
    assert all(e.component_index == 1 and e.component_count == 1 for e in events)
    assert all(e.component_id == "asr-a" for e in events)
    downloaded_series = [e.bytes_downloaded for e in events]
    assert downloaded_series == sorted(downloaded_series)
    assert events[-1].bytes_downloaded == total
    assert events[-1].overall_bytes_downloaded == total
    assert events[-1].overall_percent == pytest.approx(100.0)
    assert events[-1].component_percent == pytest.approx(100.0)


def no_staging(server, models_root: Path, final_dir: Path) -> bool:
    assert_no_staging_files(models_root)
    return not any(final_dir.rglob("*.part"))


def test_install_replaces_existing_invalid_final_dir(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"config.json": b"{}"})
    models_root = tmp_path / "models"
    final_dir = models_root / "asr-a" / "v1"
    final_dir.mkdir(parents=True)
    (final_dir / "old-sentinel.txt").write_text("old", encoding="utf-8")
    installer = make_installer(server, models_root)

    installer.install([make_component()])

    assert not (final_dir / "old-sentinel.txt").exists()
    assert (final_dir / "config.json").read_bytes() == b"{}"
    assert (final_dir / "complete.json").is_file()


def test_progress_tracks_overall_bytes_across_two_components(server, tmp_path):
    add_files(server, "org/ms-a", "rev-a", {"a.bin": b"A" * 24})
    add_files(server, "org/ms-b", "rev-b", {"b.bin": b"B" * 16, "b2.bin": b"C" * 8})
    comp_a = make_component("comp-a", ms=("org/ms-a", "rev-a"), hf=None)
    comp_b = make_component("comp-b", ms=("org/ms-b", "rev-b"), hf=None)
    installer = make_installer(server, tmp_path / "models", chunk_size=8)
    events = []

    result = installer.install([comp_a, comp_b], progress_callback=events.append)

    assert [c.component_id for c in result.installed] == ["comp-a", "comp-b"]
    assert result.total_bytes == 48
    assert {e.component_index for e in events} == {1, 2}
    assert all(e.component_count == 2 for e in events)
    assert all(e.overall_bytes_total == 48 for e in events)
    events_a = [e for e in events if e.component_index == 1]
    events_b = [e for e in events if e.component_index == 2]
    assert events_a[0].overall_bytes_downloaded == 0
    assert events_a[-1].overall_bytes_downloaded == 24
    assert events_b[0].overall_bytes_downloaded == 24
    assert events_b[0].bytes_downloaded == 0
    assert events_b[-1].bytes_downloaded == 24
    assert events_b[-1].overall_bytes_downloaded == 48
    assert [e.overall_bytes_downloaded for e in events] == sorted(
        e.overall_bytes_downloaded for e in events
    )
    assert (tmp_path / "models" / "comp-b" / "v1" / "complete.json").is_file()


# ---------------------------------------------------------------------------
# Metadata fallback / source-specific repo+revision
# ---------------------------------------------------------------------------


def test_metadata_listing_failure_falls_back_to_huggingface_own_repo_revision(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"same-name.bin": b"MS-version"})
    hf_files = add_files(server, HF_REPO, HF_REV, {"same-name.bin": b"HF-version-longer"})
    add_files(server, "org/wrong-reb", HF_REV, {"same-name.bin": b"WRONG-REPO"})

    def failing_ms(repo, revision):
        raise RuntimeError("ms metadata down")

    sources = make_sources(server, ms_lister=failing_ms)
    installer = make_installer(server, tmp_path / "models", sources=sources)
    component = make_component()

    plan = installer.build_plan([component])
    assert plan.components[0].source == "huggingface"
    assert plan.components[0].repo == HF_REPO and plan.components[0].revision == HF_REV
    assert server.requests == []

    result = installer.install([component])
    installed = result.installed[0]
    assert installed.source == "huggingface"
    assert installed.repo == HF_REPO and installed.revision == HF_REV
    final_dir = tmp_path / "models" / "asr-a" / "v1"
    assert (final_dir / "same-name.bin").read_bytes() == hf_files["same-name.bin"]
    manifest = CompleteManifest.read(final_dir / "complete.json")
    assert manifest.source == "huggingface"
    assert manifest.repo == HF_REPO and manifest.revision == HF_REV
    assert {r.source for r in server.requests} == {"huggingface"}
    assert {(r.repo, r.revision) for r in server.requests} == {(HF_REPO, HF_REV)}


def test_metadata_listing_all_sources_fail_raises_clear_error(server, tmp_path):
    def fail_ms(repo, revision):
        raise RuntimeError("ms metadata down")

    def fail_hf(repo, revision):
        raise RuntimeError("hf metadata down")

    installer = make_installer(
        server,
        tmp_path / "models",
        sources=make_sources(server, ms_lister=fail_ms, hf_lister=fail_hf),
    )
    with pytest.raises(ModelDownloadError) as excinfo:
        installer.install([make_component()])
    message = str(excinfo.value)
    assert "asr-a" in message and "v1" in message
    assert "ms metadata down" in message and "hf metadata down" in message
    assert server.requests == []


def test_huggingface_only_component_never_contacts_modelscope(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"config.json": b"ms"})
    hf_files = add_files(server, HF_REPO, HF_REV, {"config.json": b"hf"})
    installer = make_installer(server, tmp_path / "models")
    component = make_component(ms=None)

    plan = installer.build_plan([component])
    assert plan.components[0].source == "huggingface"
    installer.install([component])

    assert {r.source for r in server.requests} == {"huggingface"}
    final_dir = tmp_path / "models" / "asr-a" / "v1"
    assert (final_dir / "config.json").read_bytes() == hf_files["config.json"]


# ---------------------------------------------------------------------------
# HTTP failure handling / retries / Range / fallback
# ---------------------------------------------------------------------------


def test_retryable_500_uses_exponential_backoff_then_succeeds(server, tmp_path):
    data = add_files(server, MS_REPO, MS_REV, {"weights.bin": b"W" * 20})["weights.bin"]
    state = {"count": 0}

    def responder(record):
        if record.source == "modelscope":
            state["count"] += 1
            if state["count"] <= 2:
                return 500, {"Content-Length": "0"}, b""
        return None

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=2, backoff=0.5)
    # make_installer wires sleep_calls only when default sleep is used; it is.
    result = installer.install([make_component()])

    assert result.installed
    assert state["count"] == 3  # initial + 2 retries
    assert installer.sleep_calls == [0.5, 1.0]  # type: ignore[attr-defined]
    assert server.requests_for("huggingface") == []
    assert (tmp_path / "models" / "asr-a" / "v1" / "weights.bin").read_bytes() == data


def test_partial_response_resumes_with_range_and_verifies(server, tmp_path):
    full = bytes(range(64)) * 2  # 128 bytes
    add_files(server, MS_REPO, MS_REV, {"weights.bin": full})
    state = {"count": 0}

    def responder(record):
        if record.source == "modelscope":
            state["count"] += 1
            if state["count"] == 1:
                # Advertise the full length but close after a prefix: client must keep .part and resume.
                prefix_len = 24
                return (
                    200,
                    {
                        "Content-Length": str(len(full)),
                        "Content-Type": "application/octet-stream",
                    },
                    full[:prefix_len],
                    True,
                )
        return None

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=1, chunk_size=8)
    result = installer.install([make_component()])

    ms_requests = server.requests_for("modelscope")
    assert len(ms_requests) == 2
    assert ms_requests[0].range_header is None
    range_header = ms_requests[1].range_header
    assert range_header is not None and range_header.startswith("bytes=")
    resume_at = int(range_header[len("bytes=") :].split("-", 1)[0])
    assert 0 < resume_at < len(full)

    final_dir = tmp_path / "models" / "asr-a" / "v1"
    assert (final_dir / "weights.bin").read_bytes() == full
    manifest = CompleteManifest.read(final_dir / "complete.json")
    assert manifest.files[0].sha256 == sha(full)
    assert result.total_bytes == len(full)
    assert not list(final_dir.rglob("*.part"))
    assert_no_staging_files(tmp_path / "models")


def test_non_retryable_404_falls_back_immediately_to_hf(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"ms-version"})
    hf_data = add_files(server, HF_REPO, HF_REV, {"weights.bin": b"hf-version"})["weights.bin"]

    def responder(record):
        if record.source == "modelscope":
            return 404, {"Content-Length": "0"}, b""
        return None

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=3, backoff=0.5)
    result = installer.install([make_component()])

    assert len(server.requests_for("modelscope")) == 1  # non-retryable: no retries within source
    assert len(server.requests_for("huggingface")) == 1
    # No retry backoff was needed for a 404, and the HF request used HF's own repo/revision.
    assert installer.sleep_calls == []  # type: ignore[attr-defined]
    hf_request = server.requests_for("huggingface")[0]
    assert (hf_request.repo, hf_request.revision) == (HF_REPO, HF_REV)
    assert result.installed[0].source == "huggingface"
    final_dir = tmp_path / "models" / "asr-a" / "v1"
    assert (final_dir / "weights.bin").read_bytes() == hf_data
    manifest = CompleteManifest.read(final_dir / "complete.json")
    assert manifest.source == "huggingface" and manifest.repo == HF_REPO and manifest.revision == HF_REV


def test_retryable_503_exhausted_falls_back_to_hf_with_own_revision(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"ms"})
    hf_data = add_files(server, HF_REPO, HF_REV, {"weights.bin": b"hf-ok"})["weights.bin"]

    def responder(record):
        if record.source == "modelscope":
            return 503, {"Content-Length": "0"}, b""
        return None

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=1, backoff=0.25)
    result = installer.install([make_component()])

    ms_requests = server.requests_for("modelscope")
    assert len(ms_requests) == 2  # initial + 1 retry
    assert {(r.repo, r.revision) for r in ms_requests} == {(MS_REPO, MS_REV)}
    hf_requests = server.requests_for("huggingface")
    assert hf_requests and {(r.repo, r.revision) for r in hf_requests} == {(HF_REPO, HF_REV)}
    assert installer.sleep_calls == [0.25]  # type: ignore[attr-defined]
    assert result.installed[0].source == "huggingface"
    final_dir = tmp_path / "models" / "asr-a" / "v1"
    assert (final_dir / "weights.bin").read_bytes() == hf_data
    manifest = CompleteManifest.read(final_dir / "complete.json")
    assert manifest.revision == HF_REV
    assert_no_staging_files(tmp_path / "models")


def test_checksum_mismatch_falls_back_to_other_source(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"MS-DATA-0123456789"})
    hf_data = add_files(server, HF_REPO, HF_REV, {"weights.bin": b"HF-DATA-0123456789"})["weights.bin"]

    def responder(record):
        if record.source == "modelscope":
            original = server.files[(record.repo, record.revision, record.path)]
            corrupted = bytes([original[0] ^ 0xFF]) + original[1:]
            return 200, {"Content-Length": str(len(corrupted))}, corrupted
        return None

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=0)
    result = installer.install([make_component()])

    assert len(server.requests_for("modelscope")) == 1
    assert result.installed[0].source == "huggingface"
    final_dir = tmp_path / "models" / "asr-a" / "v1"
    assert (final_dir / "weights.bin").read_bytes() == hf_data
    assert CompleteManifest.read(final_dir / "complete.json").files[0].sha256 == sha(hf_data)
    assert_no_staging_files(tmp_path / "models")


def test_checksum_mismatch_without_fallback_fails_cleanly(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"MS-DATA-0123456789"})

    def responder(record):
        original = server.files[(record.repo, record.revision, record.path)]
        return 200, {"Content-Length": str(len(original))}, b"X" * len(original)

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=1, backoff=0.0)
    component = make_component(hf=None)

    with pytest.raises(ModelDownloadError) as excinfo:
        installer.install([component])
    message = str(excinfo.value)
    assert "SHA-256" in message
    assert len(server.requests_for("modelscope")) == 2  # initial + 1 retry
    assert server.requests_for("huggingface") == []
    assert not (tmp_path / "models" / "asr-a").exists()
    assert not (tmp_path / "models" / "asr-a" / "v1" / "complete.json").exists()
    assert_no_staging_files(tmp_path / "models")


def test_only_modelscope_configured_failure_does_not_contact_hf(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"ms"})
    add_files(server, HF_REPO, HF_REV, {"weights.bin": b"hf"})

    def responder(record):
        if record.source == "modelscope":
            return 500, {"Content-Length": "0"}, b""
        return None

    server.responder = responder
    installer = make_installer(server, tmp_path / "models", retries=0)
    component = make_component(hf=None)

    with pytest.raises(ModelDownloadError) as excinfo:
        installer.install([component])
    message = str(excinfo.value)
    assert "asr-a" in message and "HTTP 500" in message and "modelscope" in message
    assert {r.source for r in server.requests} == {"modelscope"}
    assert not (tmp_path / "models" / "asr-a").exists()
    assert_no_staging_files(tmp_path / "models")


# ---------------------------------------------------------------------------
# Cancellation, disk-space and local failures
# ---------------------------------------------------------------------------


def test_pre_cancelled_install_does_not_request_or_create_files(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"W" * 32})
    installer = make_installer(server, tmp_path / "models")
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(DownloadCancelled):
        installer.install([make_component()], cancel_event=cancel)

    assert server.requests == []
    assert not (tmp_path / "models" / "asr-a").exists()


def test_cancel_mid_download_cleans_staging_and_preserves_existing_final_dir(server, tmp_path):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"W" * 128})
    models_root = tmp_path / "models"
    final_dir = models_root / "asr-a" / "v1"
    final_dir.mkdir(parents=True)
    (final_dir / "old-sentinel.txt").write_text("old", encoding="utf-8")

    installer = make_installer(server, models_root, retries=3, chunk_size=8)
    cancel = threading.Event()
    events = []

    def on_progress(event):
        events.append(event)
        if event.bytes_downloaded > 0:
            cancel.set()

    with pytest.raises(DownloadCancelled):
        installer.install([make_component()], cancel_event=cancel, progress_callback=on_progress)

    assert events and events[0].bytes_downloaded == 0
    assert any(e.bytes_downloaded > 0 for e in events)
    assert final_dir.joinpath("old-sentinel.txt").read_text(encoding="utf-8") == "old"
    assert not (final_dir / "complete.json").exists()
    assert not (final_dir / "weights.bin").exists()
    assert_no_staging_files(models_root)
    # No retries after cancellation.
    assert len(server.requests) == 1


def test_insufficient_disk_space_aborts_before_downloads(server, tmp_path, monkeypatch):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"W" * 50})
    models_root = tmp_path / "models"
    installer = make_installer(server, models_root, reserve_mb=1)

    def fake_disk_usage(path):
        assert Path(path) == models_root
        return DiskUsage(total=10**9, used=10**9 - 50, free=50)

    monkeypatch.setattr(installer_module.shutil, "disk_usage", fake_disk_usage)

    with pytest.raises(InsufficientDiskSpaceError) as excinfo:
        installer.install([make_component()])

    err = excinfo.value
    assert err.required_bytes == 50 + 1024 * 1024
    assert err.free_bytes == 50
    assert err.path == models_root
    assert server.requests == []
    assert not (models_root / "asr-a").exists()
    assert_no_staging_files(models_root)


def test_commit_failure_restores_previous_final_dir_and_cleans_staging(server, tmp_path, monkeypatch):
    add_files(server, MS_REPO, MS_REV, {"weights.bin": b"new-data"})
    models_root = tmp_path / "models"
    final_dir = models_root / "asr-a" / "v1"
    final_dir.mkdir(parents=True)
    (final_dir / "old-sentinel.txt").write_text("old", encoding="utf-8")
    staging_str = os.path.normcase(str(models_root / ".staging" / "asr-a" / "v1"))
    final_str = os.path.normcase(str(final_dir))
    real_replace = installer_module.os.replace

    def failing_replace(src, dst):
        if os.path.normcase(str(src)) == staging_str and os.path.normcase(str(dst)) == final_str:
            raise OSError("simulated commit failure")
        return real_replace(src, dst)

    monkeypatch.setattr(installer_module.os, "replace", failing_replace)
    installer = make_installer(server, models_root)

    with pytest.raises(ModelDownloadError) as excinfo:
        installer.install([make_component()])
    assert "写入本地文件失败" in str(excinfo.value) or "提交组件目录失败" in str(excinfo.value)

    assert final_dir.joinpath("old-sentinel.txt").read_text(encoding="utf-8") == "old"
    assert not (final_dir / "weights.bin").exists()
    assert not (final_dir / "complete.json").exists()
    assert_no_staging_files(models_root)
    # Local storage failures do not trigger a pointless fallback to the other source.
    assert len(server.requests) == 1 and server.requests[0].source == "modelscope"
