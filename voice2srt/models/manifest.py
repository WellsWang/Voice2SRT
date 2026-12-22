"""Completion manifest (``complete.json``) shared by installer and local scan.

A component at ``<models_root>/<component_id>/<version>/`` is considered
locally installed only when ``complete.json`` matches the current
component_id/version and every listed file exists with the recorded size.
Hashes are verified when writing the manifest (during download) and are
available for deeper checks; the fast startup scan checks existence and size
only, as specified in the design document.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_FILENAME = "complete.json"
MANIFEST_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_relative_path(path: str) -> PurePosixPath:
    """Validate a repository-relative POSIX file path and return it.

    Rejects absolute paths, drive letters, backslashes, empty/``.``/``..``
    segments and non-canonical forms such as ``a//b`` or ``./a``. This keeps
    manifests and archive-like file lists confined below the component dir.
    """
    if not isinstance(path, str) or not path:
        raise ValueError("文件清单中的路径必须是非空字符串")
    if "\\" in path or path.startswith("/") or path.endswith("/"):
        raise ValueError(f"非法的相对路径：{path!r}")
    pure = PurePosixPath(path)
    if pure.is_absolute() or not pure.parts:
        raise ValueError(f"非法的相对路径：{path!r}")
    if any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"相对路径不能包含 . 或 ..：{path!r}")
    if str(pure) != path:
        raise ValueError(f"相对路径不是规范形式：{path!r}")
    if ":" in pure.parts[0]:
        raise ValueError(f"相对路径不能包含盘符：{path!r}")
    return pure


def _require_nonempty_str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"complete.json 字段 {key} 必须是非空字符串")
    return value


def _require_nonnegative_int(data: dict[str, Any], key: str) -> int:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"字段 {key} 必须是非负整数")
    return value


@dataclass(frozen=True)
class ManifestFile:
    """One file entry of a component manifest."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        validate_relative_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ValueError("ManifestFile.size 必须是非负整数")
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256.lower()):
            raise ValueError("ManifestFile.sha256 必须是 64 位十六进制")
        object.__setattr__(self, "sha256", self.sha256.lower())

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class CompleteManifest:
    """Contents of ``complete.json`` written after verification."""

    component_id: str
    version: str
    source: str
    repo: str
    revision: str
    files: tuple[ManifestFile, ...]
    completed_at: str
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("component_id", "version", "source", "repo", "revision", "completed_at"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"CompleteManifest.{name} 必须是非空字符串")
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"不支持的 complete.json schema_version：{self.schema_version!r}")
        files = tuple(self.files)
        if not files:
            raise ValueError("CompleteManifest.files 不能为空")
        seen: set[str] = set()
        for item in files:
            if not isinstance(item, ManifestFile):
                raise ValueError("CompleteManifest.files 只能包含 ManifestFile")
            if item.path in seen:
                raise ValueError(f"CompleteManifest 中存在重复文件路径：{item.path}")
            seen.add(item.path)
        object.__setattr__(self, "files", tuple(sorted(files, key=lambda f: f.path)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "component_id": self.component_id,
            "version": self.version,
            "source": self.source,
            "repo": self.repo,
            "revision": self.revision,
            "completed_at": self.completed_at,
            "files": [item.to_dict() for item in self.files],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "CompleteManifest":
        if not isinstance(data, dict):
            raise ValueError("complete.json 顶层必须是对象")
        schema_version = data.get("schema_version")
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise ValueError("complete.json 缺少整数 schema_version")
        raw_files = data.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError("complete.json 的 files 必须是非空数组")
        files: list[ManifestFile] = []
        for entry in raw_files:
            if not isinstance(entry, dict):
                raise ValueError("complete.json 的 files 条目必须是对象")
            path = entry.get("path")
            if not isinstance(path, str):
                raise ValueError("complete.json 的 files[].path 必须是字符串")
            size = _require_nonnegative_int(entry, "size")
            sha256 = entry.get("sha256")
            if not isinstance(sha256, str):
                raise ValueError("complete.json 的 files[].sha256 必须是字符串")
            files.append(ManifestFile(path=path, size=size, sha256=sha256))
        return cls(
            schema_version=schema_version,
            component_id=_require_nonempty_str(data, "component_id"),
            version=_require_nonempty_str(data, "version"),
            source=_require_nonempty_str(data, "source"),
            repo=_require_nonempty_str(data, "repo"),
            revision=_require_nonempty_str(data, "revision"),
            completed_at=_require_nonempty_str(data, "completed_at"),
            files=tuple(files),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"

    def write(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8", newline="\n")

    @classmethod
    def read(cls, path: Path) -> "CompleteManifest":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"无法读取 complete.json：{exc}") from exc
        return cls.from_dict(data)


__all__ = [
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA_VERSION",
    "validate_relative_path",
    "ManifestFile",
    "CompleteManifest",
]
