"""Temporary workspace helpers for decode/ASR/alignment scratch files."""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

WORKSPACE_PREFIX = "voice2srt-"


def create_workspace(
    base_dir: Path | str | None = None,
    *,
    prefix: str = WORKSPACE_PREFIX,
) -> Path:
    """Create a unique workspace directory under ``base_dir`` (or the system temp dir)."""
    base = Path(base_dir) if base_dir is not None else None
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(base) if base is not None else None))


@contextmanager
def workspace(
    base_dir: Path | str | None = None,
    *,
    prefix: str = WORKSPACE_PREFIX,
) -> Iterator[Path]:
    """Context manager that removes the workspace on success, failure or cancellation."""
    path = create_workspace(base_dir, prefix=prefix)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def purge_stale_workspaces(
    base_dir: Path | str,
    *,
    max_age_seconds: float = 24 * 3600,
    prefix: str = WORKSPACE_PREFIX,
    now: float | None = None,
) -> int:
    """Delete stale ``prefix*`` directories under ``base_dir`` older than ``max_age_seconds``.

    Used at startup to clean up leftovers from a crashed process. Regular
    files and directories with other names are never touched. Returns the
    number of directories removed.
    """
    base = Path(base_dir)
    if not base.is_dir():
        return 0
    current = time.time() if now is None else now
    cutoff = current - max_age_seconds
    removed = 0
    for child in base.iterdir():
        if not child.is_dir() or not child.name.startswith(prefix):
            continue
        try:
            mtime = child.stat().st_mtime
        except OSError:
            continue
        if mtime >= cutoff:
            continue
        shutil.rmtree(child, ignore_errors=True)
        if not child.exists():
            removed += 1
    return removed


__all__ = ["WORKSPACE_PREFIX", "create_workspace", "workspace", "purge_stale_workspaces"]
