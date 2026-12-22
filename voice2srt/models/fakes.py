"""Deterministic fakes for tests and for the M3 UI before real engines land.

FakeAsrAdapter / FakeAlignerAdapter implement the frozen M1 protocols.
FakeInstaller mimics ModelInstaller closely enough for ModelManager and UI
state-machine tests: it emits progress events, honors cancellation, writes
real ``complete.json`` manifests (unless configured otherwise) and records
which components it was asked to install.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from voice2srt.core.errors import DownloadCancelled, ModelDownloadError
from voice2srt.core.events import DownloadProgressEvent
from voice2srt.core.models import (
    AlignedUnit,
    ComponentSpec,
    RawTranscript,
)
from voice2srt.models.installer import (
    STAGING_DIRNAME,
    ComponentDownloadPlan,
    InstallPlan,
    InstallResult,
    InstalledComponent,
)
from voice2srt.models.manifest import CompleteManifest, ManifestFile
from voice2srt.models.sources import RemoteFile

# ---------------------------------------------------------------------------
# Fake inference adapters
# ---------------------------------------------------------------------------


class FakeAsrAdapter:
    """Returns a fixed transcript regardless of audio."""

    def __init__(self, text: str = "测试文本。", language: str = "Chinese") -> None:
        self.text = text
        self.language = language
        self.calls: list[tuple[int, int]] = []

    def name(self) -> str:
        return "fake_asr"

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> RawTranscript:
        self.calls.append((int(np.asarray(audio).size), int(sample_rate)))
        return RawTranscript(text=self.text, language=self.language)


class FakeAlignerAdapter:
    """Returns preset units, or a single unit covering the audio when none are preset."""

    def __init__(self, units: Sequence[AlignedUnit] | None = None) -> None:
        self._units = tuple(units) if units is not None else None
        self.calls: list[tuple[int, str, str]] = []

    def align(self, audio: np.ndarray, text: str, language: str) -> list[AlignedUnit]:
        size = int(np.asarray(audio).size)
        self.calls.append((size, text, language))
        if self._units is not None:
            return list(self._units)
        if not text:
            return []
        return [
            AlignedUnit(
                text=text,
                char_start=0,
                char_end=len(text),
                start_sample=0,
                end_sample=size,
            )
        ]


# ---------------------------------------------------------------------------
# Fake installer
# ---------------------------------------------------------------------------


@dataclass
class FakeInstaller:
    """Test double for :class:`ModelInstaller` / ``ComponentInstaller``.

    Attributes:
        models_root: Destination models directory (required before install).
        fail_components: Component IDs whose installation should fail after a
            progress event (``"*"`` fails every component).
        create_files: When False, report success in progress events but do not
            write any files/manifests (used to test post-install verification).
        emit_progress: Whether to call ``progress_callback`` with 0/50/100 events.
        calls: Recorded component tuples passed to each :meth:`install` call.
        events: All events emitted through ``progress_callback``.
    """

    models_root: Path | None = None
    fail_components: set[str] = field(default_factory=set)
    create_files: bool = True
    emit_progress: bool = True
    plan_error: str | None = None
    calls: list[tuple[ComponentSpec, ...]] = field(default_factory=list)
    events: list[DownloadProgressEvent] = field(default_factory=list)

    def build_plan(self, components: Sequence[ComponentSpec]) -> InstallPlan:
        """Metadata-only fake plan: each component is 100 fake bytes."""
        if self.plan_error:
            raise ModelDownloadError(self.plan_error)
        plans: list[ComponentDownloadPlan] = []
        for component in components:
            if component.modelscope is not None:
                source, repo, revision = (
                    "modelscope",
                    component.modelscope.repo,
                    component.modelscope.revision,
                )
            elif component.huggingface is not None:
                source, repo, revision = (
                    "huggingface",
                    component.huggingface.repo,
                    component.huggingface.revision,
                )
            else:
                source, repo, revision = "fake", f"fake/{component.id}", component.version
            plans.append(
                ComponentDownloadPlan(
                    component=component,
                    source=source,
                    repo=repo,
                    revision=revision,
                    files=(RemoteFile("weights.bin", 100, "0" * 64),),
                )
            )
        return InstallPlan(tuple(plans))

    def install(
        self,
        components: Sequence[ComponentSpec],
        *,
        cancel_event: Any = None,
        progress_callback: Callable[[DownloadProgressEvent], None] | None = None,
    ) -> InstallResult:
        items = tuple(components)
        self.calls.append(items)
        if self.models_root is None:
            raise RuntimeError("FakeInstaller.models_root must be set")
        if not items:
            return InstallResult(())
        models_root = Path(self.models_root)
        count = len(items)
        overall_total = 100 * count
        completed_before = 0
        installed: list[InstalledComponent] = []

        for index, component in enumerate(items, start=1):
            stage = models_root / STAGING_DIRNAME / component.id / component.version
            final_dir = models_root / component.id / component.version
            if stage.exists():
                shutil.rmtree(stage)
            stage.mkdir(parents=True, exist_ok=True)
            try:
                for step in (0, 50, 100):
                    if cancel_event is not None and cancel_event.is_set():
                        raise DownloadCancelled("已取消模型下载（fake）")
                    if self.emit_progress and progress_callback is not None:
                        event = DownloadProgressEvent(
                            component_id=component.id,
                            component_index=index,
                            component_count=count,
                            bytes_downloaded=step,
                            bytes_total=100,
                            overall_bytes_downloaded=completed_before + step,
                            overall_bytes_total=overall_total,
                            speed_bps=None,
                            message=f"模拟下载 {component.id}",
                        )
                        self.events.append(event)
                        progress_callback(event)
                    if (
                        (component.id in self.fail_components or "*" in self.fail_components)
                        and step == 50
                    ):
                        # Simulated failure after some bytes were reported (so error UI can show progress).
                        raise ModelDownloadError(f"模拟下载失败：{component.id}")
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled("已取消模型下载（fake）")

                if not self.create_files:
                    completed_before += 100
                    continue

                records: list[ManifestFile] = []
                for file_index in range(1):
                    rel_path = "weights.bin" if file_index == 0 else f"weights-{file_index}.bin"
                    payload = f"fake-model:{component.id}:{component.version}:{file_index}\n".encode("utf-8")
                    target = stage / rel_path
                    target.write_bytes(payload)
                    import hashlib

                    records.append(
                        ManifestFile(
                            path=rel_path,
                            size=len(payload),
                            sha256=hashlib.sha256(payload).hexdigest(),
                        )
                    )
                manifest = CompleteManifest(
                    component_id=component.id,
                    version=component.version,
                    source="fake",
                    repo=f"fake/{component.id}",
                    revision=component.version,
                    files=tuple(records),
                    completed_at="2026-12-22T00:00:00Z",
                )
                manifest.write(stage / "complete.json")
                if final_dir.exists():
                    shutil.rmtree(final_dir)
                final_dir.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage, final_dir)
                try:
                    stage.parent.rmdir()
                except OSError:
                    pass
                installed.append(
                    InstalledComponent(
                        component_id=component.id,
                        version=component.version,
                        path=final_dir,
                        source="fake",
                        repo=f"fake/{component.id}",
                        revision=component.version,
                        manifest=manifest,
                    )
                )
                completed_before += 100
            except BaseException:
                shutil.rmtree(stage, ignore_errors=True)
                try:
                    stage.parent.rmdir()
                except OSError:
                    pass
                raise

        return InstallResult(tuple(installed))


# ---------------------------------------------------------------------------
# Test helper: write a local component without running an installer
# ---------------------------------------------------------------------------


def write_fake_component(
    models_root: Path,
    component: ComponentSpec,
    *,
    files: dict[str, bytes] | None = None,
    source: str = "modelscope",
    repo: str | None = None,
    revision: str | None = None,
    write_manifest: bool = True,
    completed_at: str = "2026-12-22T00:00:00Z",
) -> Path:
    """Create a locally ready component directory for tests (optionally without manifest).

    Defaults to one file ``weights.bin`` containing deterministic bytes and a
    manifest whose source/repo/revision match the component's ModelScope
    source (or Hugging Face / fake fallbacks).
    """
    import hashlib

    comp_dir = Path(models_root) / component.id / component.version
    if comp_dir.exists():
        shutil.rmtree(comp_dir)
    comp_dir.mkdir(parents=True, exist_ok=True)
    payloads = files if files is not None else {"weights.bin": f"local:{component.id}:{component.version}\n".encode("utf-8")}
    records: list[ManifestFile] = []
    for rel, data in payloads.items():
        target = comp_dir.joinpath(*Path(rel).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records.append(ManifestFile(path=rel, size=len(data), sha256=hashlib.sha256(data).hexdigest()))

    if write_manifest:
        declared = getattr(component, source, None)
        if repo is None:
            repo = declared.repo if declared is not None else f"fake/{component.id}"
        if revision is None:
            revision = declared.revision if declared is not None else component.version
        manifest = CompleteManifest(
            component_id=component.id,
            version=component.version,
            source=source,
            repo=repo,
            revision=revision,
            files=tuple(records),
            completed_at=completed_at,
        )
        manifest.write(comp_dir / "complete.json")
    return comp_dir


__all__ = [
    "FakeAsrAdapter",
    "FakeAlignerAdapter",
    "FakeInstaller",
    "write_fake_component",
]
