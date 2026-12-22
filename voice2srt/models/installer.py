"""Model component installer.

Downloads missing components into ``<models_root>/.staging/<id>/<version>/``,
verifies sizes and SHA-256 hashes, writes ``complete.json`` and atomically
renames the staging directory to ``<models_root>/<id>/<version>/``.

Design points implemented here (see design.md 5.6–5.9 and 9.x):

* ModelScope is tried first, then Hugging Face, using each source's own repo
  and revision from the component specification.
* A local source failure falls back to the next configured source; a source
  that is not configured is never contacted.
* Per-file retries use exponential backoff and HTTP Range resume for partial
  ``.part`` files.
* Progress is reported as :class:`DownloadProgressEvent` (throttled).
* Cancellation, checksum failures and other failures never write
  ``complete.json`` or promote a staging directory; an existing final
  directory is preserved unless a fully verified replacement is committed.
* Insufficient disk space is detected before any file is downloaded.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import shutil
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import requests

from voice2srt.config import DOWNLOAD_SOURCES, DownloadConfig
from voice2srt.core.errors import (
    DownloadCancelled,
    InsufficientDiskSpaceError,
    ModelDownloadError,
)
from voice2srt.core.events import DownloadProgressEvent
from voice2srt.core.models import ComponentSpec, SourceSpec
from voice2srt.models.manifest import (
    MANIFEST_FILENAME,
    CompleteManifest,
    ManifestFile,
    validate_relative_path,
)
from voice2srt.models.sources import RemoteFile, RemoteSource, build_default_sources, USER_AGENT

STAGING_DIRNAME = ".staging"
DEFAULT_CHUNK_SIZE = 1024 * 1024
DEFAULT_HASH_CHUNK_SIZE = 1024 * 1024
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class _RetryableDownloadError(Exception):
    """Transient network/stream/checksum error; retry with backoff (and Range)."""


class _SourceDownloadError(Exception):
    """Non-retryable error for the current source; try the next source."""


class _LocalStorageError(Exception):
    """Local filesystem failure while staging; do not try another source."""


@dataclass(frozen=True)
class ComponentDownloadPlan:
    """Resolved source + file list for one component (metadata-only planning)."""

    component: ComponentSpec
    source: str
    repo: str
    revision: str
    files: tuple[RemoteFile, ...]

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)


@dataclass(frozen=True)
class InstallPlan:
    """Resolved download plans for all requested components (in order)."""

    components: tuple[ComponentDownloadPlan, ...]

    @property
    def total_bytes(self) -> int:
        return sum(plan.total_bytes for plan in self.components)


@dataclass(frozen=True)
class InstalledComponent:
    """A component committed by the installer."""

    component_id: str
    version: str
    path: Path
    source: str
    repo: str
    revision: str
    manifest: CompleteManifest


@dataclass(frozen=True)
class InstallResult:
    """Result of :meth:`ModelInstaller.install`."""

    installed: tuple[InstalledComponent, ...] = ()

    @property
    def total_bytes(self) -> int:
        return sum(f.size for item in self.installed for f in item.manifest.files)


@runtime_checkable
class ComponentInstaller(Protocol):
    """Installer contract used by :class:`ModelManager` (and FakeInstaller)."""

    def install(
        self,
        components: Sequence[ComponentSpec],
        *,
        cancel_event: Any = None,
        progress_callback: Callable[[DownloadProgressEvent], None] | None = None,
    ) -> InstallResult:
        ...


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _short_error(exc: BaseException, limit: int = 300) -> str:
    text = str(exc) or type(exc).__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _sha256_file(path: Path, chunk_size: int = DEFAULT_HASH_CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class _ProgressReporter:
    """Builds DownloadProgressEvent objects and throttles callbacks."""

    def __init__(
        self,
        callback: Callable[[DownloadProgressEvent], None] | None,
        *,
        clock: Callable[[], float],
        interval_s: float,
        component_id: str,
        component_index: int,
        component_count: int,
        component_total: int,
        completed_before: int,
        remaining_after: int,
    ) -> None:
        self._callback = callback
        self._clock = clock
        self._interval = max(0.0, interval_s)
        self._component_id = component_id
        self._component_index = component_index
        self._component_count = component_count
        self._component_total = component_total
        self._completed_before = completed_before
        self._remaining_after = remaining_after
        self._last_emit_time: float | None = None
        self._last_done_bytes = completed_before

    def emit(self, component_bytes: int, *, force: bool = False, message: str = "") -> None:
        if self._callback is None:
            return
        now = self._clock()
        if (
            not force
            and self._last_emit_time is not None
            and now - self._last_emit_time < self._interval
        ):
            return
        overall_total = self._completed_before + self._component_total + self._remaining_after
        overall_done = self._completed_before + max(0, min(component_bytes, self._component_total))
        speed: float | None = None
        if self._last_emit_time is not None and now > self._last_emit_time:
            speed = max(0.0, (overall_done - self._last_done_bytes) / (now - self._last_emit_time))
        event = DownloadProgressEvent(
            component_id=self._component_id,
            component_index=self._component_index,
            component_count=self._component_count,
            bytes_downloaded=max(0, min(component_bytes, self._component_total)),
            bytes_total=self._component_total,
            overall_bytes_downloaded=overall_done,
            overall_bytes_total=overall_total,
            speed_bps=speed,
            message=message,
        )
        self._last_emit_time = now
        self._last_done_bytes = overall_done
        try:
            self._callback(event)
        except Exception:  # noqa: BLE001 - UI callback bugs must never abort/corrupt a download
            pass


class ModelInstaller:
    """Downloads, verifies and commits model components."""

    def __init__(
        self,
        models_root: Path | str,
        *,
        config: DownloadConfig | None = None,
        sources: Mapping[str, RemoteSource] | None = None,
        source_order: Sequence[str] | None = None,
        retries_per_source: int | None = None,
        reserve_mb: int | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        hash_chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
        retry_backoff_s: float = 0.5,
        progress_interval_s: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        session: requests.Session | None = None,
    ) -> None:
        cfg = config if config is not None else DownloadConfig()
        effective_order = tuple(source_order) if source_order is not None else cfg.source_order
        effective = DownloadConfig(
            source_order=effective_order,
            retries_per_source=cfg.retries_per_source if retries_per_source is None else retries_per_source,
            reserve_mb=cfg.reserve_mb if reserve_mb is None else reserve_mb,
        )
        if connect_timeout <= 0 or read_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if chunk_size <= 0 or hash_chunk_size <= 0:
            raise ValueError("chunk sizes must be positive")
        if retry_backoff_s < 0 or progress_interval_s < 0:
            raise ValueError("backoff/interval must be non-negative")

        self.models_root = Path(models_root)
        self.source_order = effective.source_order
        self.retries_per_source = effective.retries_per_source
        self.reserve_mb = effective.reserve_mb
        self.retry_backoff_s = retry_backoff_s
        self.progress_interval_s = progress_interval_s
        self.chunk_size = chunk_size
        self.hash_chunk_size = hash_chunk_size
        self._timeout = (connect_timeout, read_timeout)
        self._sleep = sleep
        self._clock = clock
        self._sources: dict[str, RemoteSource] = (
            dict(sources) if sources is not None else build_default_sources()
        )
        self._session = session if session is not None else requests.Session()

    # ------------------------------------------------------------------ paths

    def _final_dir(self, component: ComponentSpec) -> Path:
        return self.models_root / component.id / component.version

    def _staging_dir(self, component: ComponentSpec) -> Path:
        return self.models_root / STAGING_DIRNAME / component.id / component.version

    # ------------------------------------------------------------- planning

    def _source_candidates(
        self, component: ComponentSpec
    ) -> tuple[list[tuple[str, SourceSpec, RemoteSource]], list[str]]:
        candidates: list[tuple[str, SourceSpec, RemoteSource]] = []
        errors: list[str] = []
        for name in self.source_order:
            spec = component.modelscope if name == "modelscope" else component.huggingface
            if spec is None:
                continue
            source = self._sources.get(name)
            if source is None:
                errors.append(f"{name}: 未提供该来源的下载客户端")
                continue
            candidates.append((name, spec, source))
        if not candidates and not errors:
            errors.append("组件没有配置任何可用来源")
        return candidates, errors

    @staticmethod
    def _normalize_files(files: Sequence[RemoteFile]) -> tuple[RemoteFile, ...]:
        if not files:
            raise ValueError("文件清单为空")
        normalized: list[RemoteFile] = []
        seen: set[str] = set()
        for item in files:
            if not isinstance(item, RemoteFile):
                raise ValueError(f"文件清单条目类型无效：{type(item).__name__}")
            if item.path in seen:
                raise ValueError(f"文件清单包含重复路径：{item.path}")
            if item.path == MANIFEST_FILENAME:
                raise ValueError(f"仓库文件与完成标记冲突：{item.path}")
            seen.add(item.path)
            normalized.append(item)
        return tuple(normalized)

    def build_plan(self, components: Sequence[ComponentSpec]) -> InstallPlan:
        """Resolve source + file list for each component without downloading bytes.

        Raises :class:`ModelDownloadError` if no configured source can list a
        component's files. Raises :class:`DownloadCancelled` only if a source
        raises it (metadata listing itself is not chunk-cancellable).
        """
        plans: list[ComponentDownloadPlan] = []
        for component in components:
            candidates, errors = self._source_candidates(component)
            chosen: ComponentDownloadPlan | None = None
            for name, spec, source in candidates:
                try:
                    listed = source.list_files(spec.repo, spec.revision)
                    files = self._normalize_files(list(listed))
                except DownloadCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - source errors are converted
                    errors.append(f"{name}: {_short_error(exc)}")
                    continue
                chosen = ComponentDownloadPlan(
                    component=component,
                    source=name,
                    repo=spec.repo,
                    revision=spec.revision,
                    files=files,
                )
                break
            if chosen is None:
                raise ModelDownloadError(
                    f"无法获取组件 {component.id}（version {component.version}）的下载清单："
                    + "；".join(errors or ["没有可用的下载来源"])
                )
            plans.append(chosen)
        return InstallPlan(tuple(plans))

    # ------------------------------------------------------------- installing

    def install(
        self,
        components: Sequence[ComponentSpec],
        *,
        cancel_event: Any = None,
        progress_callback: Callable[[DownloadProgressEvent], None] | None = None,
    ) -> InstallResult:
        """Download and commit all ``components``.

        ``components`` should be the missing components only; shared
        components are downloaded once by the caller. Raises
        :class:`DownloadCancelled`, :class:`InsufficientDiskSpaceError` or
        :class:`ModelDownloadError`.
        """
        component_list = tuple(components)
        if not component_list:
            return InstallResult(())
        self._check_cancel(cancel_event)
        plan = self.build_plan(component_list)
        self._check_disk_space(plan.total_bytes)

        installed: list[InstalledComponent] = []
        completed_bytes = 0
        count = len(component_list)
        for index, component_plan in enumerate(plan.components, start=1):
            self._check_cancel(cancel_event)
            remaining_after = sum(p.total_bytes for p in plan.components[index:])
            item = self._install_component(
                component_plan,
                component_index=index,
                component_count=count,
                completed_before=completed_bytes,
                remaining_after=remaining_after,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
            installed.append(item)
            completed_bytes += sum(f.size for f in item.manifest.files)
        return InstallResult(tuple(installed))

    def _check_disk_space(self, total_bytes: int) -> None:
        required = total_bytes + self.reserve_mb * 1024 * 1024
        try:
            self.models_root.mkdir(parents=True, exist_ok=True)
            usage = shutil.disk_usage(self.models_root)
        except OSError as exc:
            raise ModelDownloadError(f"无法检查模型目录磁盘空间 {self.models_root}：{exc}") from exc
        if usage.free < required:
            raise InsufficientDiskSpaceError(required, usage.free, self.models_root)

    @staticmethod
    def _check_cancel(cancel_event: Any) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled("已取消模型下载")

    def _install_component(
        self,
        primary: ComponentDownloadPlan,
        *,
        component_index: int,
        component_count: int,
        completed_before: int,
        remaining_after: int,
        cancel_event: Any,
        progress_callback: Callable[[DownloadProgressEvent], None] | None,
    ) -> InstalledComponent:
        component = primary.component
        candidates, errors = self._source_candidates(component)
        start_index = 0
        for idx, (name, spec, _source) in enumerate(candidates):
            if name == primary.source and spec.repo == primary.repo and spec.revision == primary.revision:
                start_index = idx
                break

        for pos in range(start_index, len(candidates)):
            name, spec, source = candidates[pos]
            self._check_cancel(cancel_event)
            if pos == start_index:
                files = primary.files
            else:
                try:
                    listed = source.list_files(spec.repo, spec.revision)
                    files = self._normalize_files(list(listed))
                except DownloadCancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{name}: {_short_error(exc)}")
                    continue

            total_bytes = sum(f.size for f in files)
            staging_dir = self._prepare_staging(component)
            reporter = _ProgressReporter(
                progress_callback,
                clock=self._clock,
                interval_s=self.progress_interval_s,
                component_id=component.id,
                component_index=component_index,
                component_count=component_count,
                component_total=total_bytes,
                completed_before=completed_before,
                remaining_after=remaining_after,
            )
            try:
                records = self._download_files(
                    component=component,
                    source_name=name,
                    source=source,
                    repo=spec.repo,
                    revision=spec.revision,
                    files=files,
                    staging_dir=staging_dir,
                    reporter=reporter,
                    cancel_event=cancel_event,
                )
                self._check_cancel(cancel_event)
                self._verify_staging(staging_dir, records)
                manifest = CompleteManifest(
                    component_id=component.id,
                    version=component.version,
                    source=name,
                    repo=spec.repo,
                    revision=spec.revision,
                    files=tuple(records),
                    completed_at=_now_utc_iso(),
                )
                self._write_manifest(staging_dir, manifest)
                self._commit_staging(staging_dir, self._final_dir(component))
                reporter.emit(total_bytes, force=True, message=f"组件 {component.id} 下载完成")
                return InstalledComponent(
                    component_id=component.id,
                    version=component.version,
                    path=self._final_dir(component),
                    source=name,
                    repo=spec.repo,
                    revision=spec.revision,
                    manifest=manifest,
                )
            except DownloadCancelled:
                self._cleanup_staging(component)
                raise
            except _LocalStorageError as exc:
                self._cleanup_staging(component)
                raise ModelDownloadError(f"组件 {component.id} 写入本地文件失败：{exc}") from exc
            except (_SourceDownloadError, _RetryableDownloadError, OSError, ValueError) as exc:
                self._cleanup_staging(component)
                errors.append(f"{name}: {_short_error(exc)}")
                continue
            except BaseException:
                # Unexpected error/KeyboardInterrupt while staging: never leave half-written staging.
                self._cleanup_staging(component)
                raise

        raise ModelDownloadError(
            f"组件 {component.id}（version {component.version}）下载失败："
            + "；".join(errors or ["没有可用的下载来源"])
        )

    # -------------------------------------------------------------- staging

    def _prepare_staging(self, component: ComponentSpec) -> Path:
        staging_root = self.models_root / STAGING_DIRNAME / component.id
        staging_dir = staging_root / component.version
        try:
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            staging_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ModelDownloadError(f"无法准备暂存目录 {staging_dir}：{exc}") from exc
        return staging_dir

    def _cleanup_staging(self, component: ComponentSpec) -> None:
        staging_root = self.models_root / STAGING_DIRNAME / component.id
        staging_dir = staging_root / component.version
        shutil.rmtree(staging_dir, ignore_errors=True)
        try:
            staging_root.rmdir()  # only removes if empty
        except OSError:
            pass

    def _write_manifest(self, staging_dir: Path, manifest: CompleteManifest) -> None:
        try:
            manifest.write(staging_dir / MANIFEST_FILENAME)
        except OSError as exc:
            raise _LocalStorageError(f"写入 {MANIFEST_FILENAME} 失败：{exc}") from exc

    def _commit_staging(self, staging_dir: Path, final_dir: Path) -> None:
        backup: Path | None = None
        try:
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            if final_dir.exists():
                backup = staging_dir.parent / f".backup-{final_dir.name}-{uuid.uuid4().hex}"
                os.replace(final_dir, backup)
            try:
                os.replace(staging_dir, final_dir)
            except OSError:
                if backup is not None and backup.exists() and not final_dir.exists():
                    try:
                        os.replace(backup, final_dir)
                    except OSError:
                        pass
                raise
            if backup is not None:
                shutil.rmtree(backup, ignore_errors=True)
            try:
                staging_dir.parent.rmdir()  # clean empty .staging/<component_id>
            except OSError:
                pass
        except _LocalStorageError:
            raise
        except OSError as exc:
            raise _LocalStorageError(f"提交组件目录失败：{exc}") from exc

    # ------------------------------------------------------------ downloads

    def _download_files(
        self,
        *,
        component: ComponentSpec,
        source_name: str,
        source: RemoteSource,
        repo: str,
        revision: str,
        files: Sequence[RemoteFile],
        staging_dir: Path,
        reporter: _ProgressReporter,
        cancel_event: Any,
    ) -> list[ManifestFile]:
        total_bytes = sum(f.size for f in files)
        reporter.emit(0, force=True, message=f"正在下载 {component.id}")
        records: list[ManifestFile] = []
        base_bytes = 0
        for remote in files:
            self._check_cancel(cancel_event)
            sha256_hex = self._download_file_with_retries(
                source=source,
                repo=repo,
                revision=revision,
                remote=remote,
                staging_dir=staging_dir,
                base_bytes=base_bytes,
                reporter=reporter,
                cancel_event=cancel_event,
            )
            records.append(ManifestFile(path=remote.path, size=remote.size, sha256=sha256_hex))
            base_bytes += remote.size
        self._check_cancel(cancel_event)
        reporter.emit(total_bytes, force=True, message="正在校验文件…")
        return records

    def _download_file_with_retries(
        self,
        *,
        source: RemoteSource,
        repo: str,
        revision: str,
        remote: RemoteFile,
        staging_dir: Path,
        base_bytes: int,
        reporter: _ProgressReporter,
        cancel_event: Any,
    ) -> str:
        attempts = self.retries_per_source + 1
        last_error: BaseException | None = None
        for attempt in range(1, attempts + 1):
            self._check_cancel(cancel_event)
            try:
                return self._download_file_once(
                    source=source,
                    repo=repo,
                    revision=revision,
                    remote=remote,
                    staging_dir=staging_dir,
                    base_bytes=base_bytes,
                    reporter=reporter,
                    cancel_event=cancel_event,
                )
            except DownloadCancelled:
                raise
            except _RetryableDownloadError as exc:
                last_error = exc
                if attempt < attempts:
                    delay = self.retry_backoff_s * (2 ** (attempt - 1))
                    if delay > 0:
                        self._sleep(delay)
                    continue
            except _SourceDownloadError as exc:
                raise _SourceDownloadError(f"文件 {remote.path} 下载失败：{exc}") from exc
        raise _SourceDownloadError(
            f"文件 {remote.path} 重试 {attempts} 次后仍失败：{_short_error(last_error) if last_error else '未知错误'}"
        )

    def _download_file_once(
        self,
        *,
        source: RemoteSource,
        repo: str,
        revision: str,
        remote: RemoteFile,
        staging_dir: Path,
        base_bytes: int,
        reporter: _ProgressReporter,
        cancel_event: Any,
    ) -> str:
        rel = validate_relative_path(remote.path)
        final_path = staging_dir.joinpath(*rel.parts)
        part_path = final_path.with_name(final_path.name + ".part")
        try:
            final_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise _LocalStorageError(f"无法创建暂存子目录：{exc}") from exc

        existing = 0
        if part_path.exists():
            try:
                existing = part_path.stat().st_size
            except OSError as exc:
                raise _LocalStorageError(f"无法读取暂存文件大小：{exc}") from exc
            if existing > remote.size:
                try:
                    part_path.unlink()
                except OSError as exc:
                    raise _LocalStorageError(f"无法删除无效的 .part 文件：{exc}") from exc
                existing = 0
            elif existing == remote.size and existing > 0:
                # A previous attempt may have finished the bytes but failed late; verify and skip network.
                try:
                    sha_existing = _sha256_file(part_path, self.hash_chunk_size)
                except OSError as exc:
                    raise _LocalStorageError(f"无法校验暂存文件：{exc}") from exc
                if remote.sha256 is None or sha_existing == remote.sha256:
                    try:
                        os.replace(part_path, final_path)
                    except OSError as exc:
                        raise _LocalStorageError(f"无法完成暂存文件：{exc}") from exc
                    reporter.emit(base_bytes + remote.size, force=True, message=f"已下载 {remote.path}")
                    return sha_existing
                try:
                    part_path.unlink()
                except OSError as exc:
                    raise _LocalStorageError(f"无法删除校验失败的 .part 文件：{exc}") from exc
                existing = 0

        url = source.download_url(repo, revision, remote.path)
        headers: dict[str, str] = {
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "identity",
        }
        headers.update(source.request_headers())
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            response = self._session.get(
                url,
                headers=headers,
                stream=True,
                timeout=self._timeout,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            raise _RetryableDownloadError(f"网络错误：{exc}") from exc

        try:
            status = response.status_code
            if status == 416 and existing == remote.size and existing > 0:
                # The partial file already covers the whole resource; verify below.
                pass
            elif status in (200, 206):
                offset = existing if (existing > 0 and status == 206) else 0
                mode = "ab" if offset > 0 else "wb"
                written = offset
                try:
                    handle = open(part_path, mode)
                except OSError as exc:
                    raise _LocalStorageError(f"无法写入暂存文件：{exc}") from exc
                try:
                    with handle:
                        try:
                            for chunk in response.iter_content(chunk_size=self.chunk_size):
                                self._check_cancel(cancel_event)
                                if not chunk:
                                    continue
                                try:
                                    handle.write(chunk)
                                except OSError as exc:
                                    raise _LocalStorageError(f"写入暂存文件失败：{exc}") from exc
                                written += len(chunk)
                                reporter.emit(
                                    base_bytes + written,
                                    message=f"正在下载 {remote.path}",
                                )
                        except (requests.RequestException, http.client.HTTPException, OSError) as exc:
                            # Keep the .part file so the next retry can resume with Range.
                            raise _RetryableDownloadError(f"下载流中断：{_short_error(exc)}") from exc
                finally:
                    if not handle.closed:
                        handle.close()
                self._check_cancel(cancel_event)
            elif status in _RETRYABLE_STATUS:
                raise _RetryableDownloadError(f"HTTP {status}")
            else:
                raise _SourceDownloadError(f"HTTP {status}")
        finally:
            response.close()

        try:
            actual_size = part_path.stat().st_size
        except OSError as exc:
            raise _LocalStorageError(f"无法读取暂存文件大小：{exc}") from exc
        if actual_size < remote.size:
            # Keep the partial file for a Range-resumed retry.
            raise _RetryableDownloadError(f"文件不完整：{actual_size}/{remote.size} 字节")
        if actual_size > remote.size:
            try:
                part_path.unlink()
            except OSError as exc:
                raise _LocalStorageError(f"无法删除超长暂存文件：{exc}") from exc
            raise _RetryableDownloadError(f"文件大小超出预期：{actual_size} > {remote.size}")

        try:
            sha_hex = _sha256_file(part_path, self.hash_chunk_size)
        except OSError as exc:
            raise _LocalStorageError(f"无法计算文件哈希：{exc}") from exc

        if remote.sha256 is not None and sha_hex != remote.sha256:
            try:
                part_path.unlink()
            except OSError as exc:
                raise _LocalStorageError(f"无法删除校验失败的暂存文件：{exc}") from exc
            raise _RetryableDownloadError(f"SHA-256 校验失败：{remote.path}")

        try:
            os.replace(part_path, final_path)
        except OSError as exc:
            raise _LocalStorageError(f"无法完成暂存文件：{exc}") from exc
        reporter.emit(base_bytes + remote.size, force=True, message=f"已下载 {remote.path}")
        return sha_hex

    def _verify_staging(self, staging_dir: Path, records: Sequence[ManifestFile]) -> None:
        """Final manifest check: every file exists with recorded size and SHA-256."""
        for record in records:
            rel = validate_relative_path(record.path)
            target = staging_dir.joinpath(*rel.parts)
            try:
                if not target.is_file():
                    raise _SourceDownloadError(f"校验失败：缺少文件 {record.path}")
                size = target.stat().st_size
                if size != record.size:
                    raise _SourceDownloadError(
                        f"校验失败：{record.path} 大小不符（{size} != {record.size}）"
                    )
                sha_hex = _sha256_file(target, self.hash_chunk_size)
            except OSError as exc:
                raise _LocalStorageError(f"校验暂存文件失败：{exc}") from exc
            if sha_hex != record.sha256:
                raise _SourceDownloadError(f"校验失败：{record.path} SHA-256 不一致")


__all__ = [
    "STAGING_DIRNAME",
    "DEFAULT_CHUNK_SIZE",
    "ComponentDownloadPlan",
    "InstallPlan",
    "InstalledComponent",
    "InstallResult",
    "ComponentInstaller",
    "ModelInstaller",
]
