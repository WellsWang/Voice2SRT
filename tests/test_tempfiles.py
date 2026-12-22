from __future__ import annotations

import os
import time

import pytest

from voice2srt.tempfiles import (
    WORKSPACE_PREFIX,
    create_workspace,
    purge_stale_workspaces,
    workspace,
)

pytestmark = pytest.mark.unit


def test_workspace_creates_under_base_and_cleans_up(tmp_path):
    base = tmp_path / "temp-root"
    with workspace(base) as path:
        assert path.is_dir()
        assert path.parent == base
        assert path.name.startswith(WORKSPACE_PREFIX)
        (path / "nested").mkdir()
        (path / "nested" / "file.bin").write_bytes(b"abc")
    assert not path.exists()
    assert base.is_dir()  # base itself is preserved


def test_workspace_cleans_up_when_body_raises(tmp_path):
    base = tmp_path / "temp-root"
    leaked = None
    with pytest.raises(RuntimeError):
        with workspace(base) as path:
            leaked = path
            (path / "file.txt").write_text("x", encoding="utf-8")
            raise RuntimeError("boom")
    assert leaked is not None
    assert not leaked.exists()


def test_create_workspace_creates_missing_base(tmp_path):
    base = tmp_path / "deep" / "nested"
    path = create_workspace(base, prefix="job-")
    try:
        assert path.is_dir()
        assert path.parent == base
        assert path.name.startswith("job-")
    finally:
        path.rmdir()


def test_purge_stale_workspaces_only_removes_old_prefixed_directories(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    old_workspace = base / f"{WORKSPACE_PREFIX}old"
    new_workspace = base / f"{WORKSPACE_PREFIX}new"
    other_old = base / "keep-old"
    old_file = base / f"{WORKSPACE_PREFIX}file"
    for directory in (old_workspace, new_workspace, other_old):
        directory.mkdir()
        (directory / "payload.txt").write_text("x", encoding="utf-8")
    old_file.write_text("x", encoding="utf-8")

    now = time.time()
    old_time = now - 7200
    for item in (old_workspace, other_old, old_file):
        os.utime(item, (old_time, old_time))
    os.utime(new_workspace, (now, now))

    removed = purge_stale_workspaces(base, max_age_seconds=3600, now=now)
    assert removed == 1
    assert not old_workspace.exists()
    assert new_workspace.exists()
    assert other_old.exists()
    assert old_file.exists()


def test_purge_stale_workspaces_missing_base_returns_zero(tmp_path):
    assert purge_stale_workspaces(tmp_path / "missing") == 0
