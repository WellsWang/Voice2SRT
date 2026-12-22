"""Remote download sources (ModelScope primary, Hugging Face fallback).

Each source uses its own repository id and revision from ``models.toml``.
ModelScope and Hugging Face commit hashes are not interchangeable (M0), so
the installer never reuses one source's revision for the other.

The source classes only resolve file metadata and download URLs; retrying,
Range resume, checksum verification and staging live in ``installer.py``.
For tests, both classes accept an injected ``lister`` callable and a custom
``endpoint`` so they can talk to a local HTTP server without touching the
network.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from urllib.parse import quote, urlencode

import requests

from voice2srt.models.manifest import validate_relative_path

USER_AGENT = "Voice2SRT/0.1.0 (+local)"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MODELSCOPE_DEFAULT_ENDPOINT = "https://modelscope.cn"
_HUGGINGFACE_DEFAULT_ENDPOINT = "https://huggingface.co"


@dataclass(frozen=True)
class RemoteFile:
    """One remote file to download (repository-relative POSIX path)."""

    path: str
    size: int
    sha256: str | None = None

    def __post_init__(self) -> None:
        validate_relative_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 0:
            raise ValueError(f"RemoteFile.size 必须是非负整数：{self.path!r}")
        if self.sha256 is not None:
            lowered = self.sha256.lower()
            if not _SHA256_RE.match(lowered):
                raise ValueError(f"RemoteFile.sha256 必须是 64 位十六进制：{self.path!r}")
            object.__setattr__(self, "sha256", lowered)


FileLister = Callable[[str, str], Sequence["RemoteFile"]]


@runtime_checkable
class RemoteSource(Protocol):
    """Metadata + URL provider for one download source."""

    name: str

    def list_files(self, repo: str, revision: str) -> list[RemoteFile]:
        """Return the files of ``repo`` at the exact ``revision``."""
        ...

    def download_url(self, repo: str, revision: str, file_path: str) -> str:
        """Return the direct URL for one file at the exact ``revision``."""
        ...

    def request_headers(self) -> Mapping[str, str]:
        """Return source-specific headers (e.g. User-Agent) for downloads."""
        ...


class ModelScopeSource:
    """ModelScope source using HubApi metadata and the public file API for bytes."""

    name = "modelscope"

    def __init__(
        self,
        endpoint: str = _MODELSCOPE_DEFAULT_ENDPOINT,
        *,
        lister: FileLister | None = None,
        user_agent: str = USER_AGENT,
        timeout: float = 30.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self._lister = lister
        self._user_agent = user_agent
        self.timeout = timeout

    def list_files(self, repo: str, revision: str) -> list[RemoteFile]:
        if self._lister is not None:
            return [RemoteFile(f.path, f.size, f.sha256) for f in self._lister(repo, revision)]

        # Imported lazily so offline tests and app startup do not load ModelScope SDK.
        from modelscope_hub import HubApi

        api = HubApi(endpoint=self.endpoint)
        infos = api.list_repo_files(repo, "model", revision=revision)
        files: list[RemoteFile] = []
        for info in infos:
            file_type = getattr(info, "type", "blob")
            if file_type not in ("blob", "file", "", None):
                continue
            path = getattr(info, "path", None)
            if not isinstance(path, str) or not path:
                continue
            sha = getattr(info, "sha256", None)
            files.append(
                RemoteFile(
                    path=path,
                    size=int(getattr(info, "size", 0) or 0),
                    sha256=sha if isinstance(sha, str) and sha else None,
                )
            )
        return files

    def download_url(self, repo: str, revision: str, file_path: str) -> str:
        query = urlencode({"Revision": revision, "FilePath": file_path})
        return f"{self.endpoint}/api/v1/models/{quote(repo, safe='/')}/repo?{query}"

    def request_headers(self) -> Mapping[str, str]:
        return {"User-Agent": self._user_agent}


class HuggingFaceSource:
    """Hugging Face source using the public REST API and resolve URLs."""

    name = "huggingface"

    def __init__(
        self,
        endpoint: str = _HUGGINGFACE_DEFAULT_ENDPOINT,
        *,
        lister: FileLister | None = None,
        user_agent: str = USER_AGENT,
        timeout: float = 30.0,
        session: requests.Session | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self._lister = lister
        self._user_agent = user_agent
        self.timeout = timeout
        self._session = session

    def list_files(self, repo: str, revision: str) -> list[RemoteFile]:
        if self._lister is not None:
            return [RemoteFile(f.path, f.size, f.sha256) for f in self._lister(repo, revision)]

        url = (
            f"{self.endpoint}/api/models/{quote(repo, safe='/')}"
            f"/revision/{quote(revision, safe='')}"
        )
        session = self._session or requests.Session()
        close_after = self._session is None
        try:
            response = session.get(
                url,
                params={"blobs": "true"},
                headers={"User-Agent": self._user_agent},
                timeout=(min(10.0, self.timeout), self.timeout),
            )
            response.raise_for_status()
            data = response.json()
        finally:
            if close_after:
                session.close()

        siblings = data.get("siblings") if isinstance(data, dict) else None
        if not isinstance(siblings, list):
            raise ValueError("Hugging Face 元数据缺少 siblings 文件列表")
        files: list[RemoteFile] = []
        for entry in siblings:
            if not isinstance(entry, dict):
                continue
            path = entry.get("rfilename")
            if not isinstance(path, str) or not path:
                continue
            size = entry.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError(f"Hugging Face 文件 {path!r} 缺少有效 size")
            sha: str | None = None
            lfs = entry.get("lfs")
            if isinstance(lfs, dict) and isinstance(lfs.get("sha256"), str):
                sha = lfs["sha256"]
            elif isinstance(entry.get("sha256"), str):
                # Some mirrors expose sha256 directly; standard HF only has lfs.sha256.
                sha = entry["sha256"]
            files.append(RemoteFile(path=path, size=size, sha256=sha))
        return files

    def download_url(self, repo: str, revision: str, file_path: str) -> str:
        return (
            f"{self.endpoint}/{quote(repo, safe='/')}/resolve/"
            f"{quote(revision, safe='')}/{quote(file_path, safe='/')}?download=true"
        )

    def request_headers(self) -> Mapping[str, str]:
        return {"User-Agent": self._user_agent}


def build_default_sources(*, user_agent: str = USER_AGENT, timeout: float = 30.0) -> dict[str, RemoteSource]:
    """Create the real network sources keyed by their canonical names."""
    return {
        "modelscope": ModelScopeSource(user_agent=user_agent, timeout=timeout),
        "huggingface": HuggingFaceSource(user_agent=user_agent, timeout=timeout),
    }


__all__ = [
    "USER_AGENT",
    "RemoteFile",
    "FileLister",
    "RemoteSource",
    "ModelScopeSource",
    "HuggingFaceSource",
    "build_default_sources",
]
