"""Model catalog lifecycle, local install scanning, selection and downloads.

This is the UI-agnostic backend for FR-07, FR-08 and FR-10. M3 wraps it in
Tkinter dialogs; everything here works without a display.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from voice2srt.config import AppPaths, DownloadConfig
from voice2srt.core.errors import DownloadCancelled, ModelDownloadError, ModelNotFoundError
from voice2srt.core.events import DownloadProgressEvent
from voice2srt.core.models import ComponentSpec, ModelSpec
from voice2srt.models.adapters import AdapterRegistry, builtin_adapter_registry
from voice2srt.models.catalog_loader import (
    CatalogIssue,
    CatalogSnapshot,
    CatalogState,
    CatalogStore,
    IssueLevel,
)
from voice2srt.models.installer import (
    ComponentInstaller,
    InstalledComponent,
    InstallPlan,
    ModelInstaller,
)
from voice2srt.models.manifest import (
    MANIFEST_FILENAME,
    CompleteManifest,
)

LOCAL_LABEL_SUFFIX = "（本地）"
EMPTY_CATALOG_MESSAGE = "模型清单为空，请在模型配置中添加 enabled = true 的模型"


def format_model_label(display_name: str, is_local: bool) -> str:
    """Dropdown text rule: ``display_name`` + full-width ``（本地）`` when installed."""
    return f"{display_name}{LOCAL_LABEL_SUFFIX}" if is_local else display_name


@dataclass(frozen=True)
class ComponentLocalStatus:
    """Fast local-installation check for one component."""

    component_id: str
    version: str
    path: Path
    ready: bool
    reason: str | None = None
    manifest: CompleteManifest | None = None
    warning: str | None = None


@dataclass(frozen=True)
class ModelOption:
    """One selectable model as shown in the dropdown."""

    id: str
    display_name: str
    label: str
    is_local: bool
    recommended: bool
    sort_order: int


@dataclass(frozen=True)
class ReloadResult:
    """Outcome of :meth:`ModelManager.reload`, including selection reconciliation."""

    snapshot: CatalogSnapshot
    reloaded: bool
    config_error: str | None
    fallback_used: bool
    last_good_error: str | None
    errors: tuple[CatalogIssue, ...]
    warnings: tuple[CatalogIssue, ...]
    selection_changed: bool
    previous_model_id: str | None
    selected_model_id: str | None
    selection_message: str | None


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of :meth:`ModelManager.download_model`."""

    model_id: str
    already_local: bool
    installed: tuple[InstalledComponent, ...] = ()


class ModelManager:
    """Coordinates catalog snapshots, local status, selection and installation."""

    def __init__(
        self,
        paths: AppPaths,
        *,
        registry: AdapterRegistry | None = None,
        installer: ComponentInstaller | None = None,
        template_path: Path | str | None = None,
        download_config: DownloadConfig | None = None,
        catalog_store: CatalogStore | None = None,
    ) -> None:
        self.paths = paths
        self.models_root = Path(paths.models_dir)
        self._registry = registry if registry is not None else builtin_adapter_registry()
        self._catalog_store = (
            catalog_store
            if catalog_store is not None
            else CatalogStore(
                paths.models_config_path,
                paths.last_good_models_path,
                template_path=template_path,
                registry=self._registry,
            )
        )
        effective_download = download_config if download_config is not None else DownloadConfig()
        self._installer: ComponentInstaller = (
            installer
            if installer is not None
            else ModelInstaller(self.models_root, config=effective_download)
        )

        self._state: CatalogState | None = None
        self._selected_model_id: str | None = None
        self._component_status: dict[str, ComponentLocalStatus] = {}
        self._local_warnings: tuple[CatalogIssue, ...] = ()
        self._options: tuple[ModelOption, ...] = ()
        self.last_reload: ReloadResult | None = None
        self.reload()

    # ------------------------------------------------------------- properties

    @property
    def catalog_state(self) -> CatalogState:
        assert self._state is not None
        return self._state

    @property
    def snapshot(self) -> CatalogSnapshot:
        return self.catalog_state.snapshot

    @property
    def selected_model_id(self) -> str | None:
        return self._selected_model_id

    @property
    def options(self) -> tuple[ModelOption, ...]:
        """Enabled models in dropdown order, with fresh local labels."""
        return self._options

    @property
    def local_warnings(self) -> tuple[CatalogIssue, ...]:
        return self._local_warnings

    @property
    def warnings(self) -> tuple[CatalogIssue, ...]:
        return self.snapshot.warnings + self._local_warnings

    @property
    def errors(self) -> tuple[CatalogIssue, ...]:
        return self.snapshot.errors

    # ------------------------------------------------------------- reload/scan

    def reload(self, *, force: bool = False) -> ReloadResult:
        """Reload the user catalog if changed (or forced), rescan local state, reconcile selection."""
        state = self._catalog_store.load(force=force)
        self._state = state
        self._rescan_local()

        previous = self._selected_model_id
        enabled_ids = set(self.snapshot.enabled_ids)
        selection_message: str | None = None
        if previous is not None and previous in enabled_ids:
            selected = previous
            selection_changed = False
        else:
            selected = self.snapshot.default_model_id
            selection_changed = selected != previous
            if selected is None:
                selection_message = EMPTY_CATALOG_MESSAGE
            elif previous is not None:
                selection_message = f"原选择已不在模型清单中，已切换为 {selected}"
        self._selected_model_id = selected

        result = ReloadResult(
            snapshot=self.snapshot,
            reloaded=state.reloaded,
            config_error=state.config_error,
            fallback_used=state.fallback_used,
            last_good_error=state.last_good_error,
            errors=self.snapshot.errors,
            warnings=self.warnings,
            selection_changed=selection_changed,
            previous_model_id=previous,
            selected_model_id=selected,
            selection_message=selection_message,
        )
        self.last_reload = result
        return result

    def refresh_local(self) -> None:
        """Rescan the models directory without reloading the catalog file."""
        self._rescan_local()

    def _rescan_local(self) -> None:
        statuses: dict[str, ComponentLocalStatus] = {}
        local_warnings: list[CatalogIssue] = []
        for component_id, component in self.snapshot.components.items():
            status = self._check_component(component)
            statuses[component_id] = status
            if status.ready and status.warning:
                local_warnings.append(
                    CatalogIssue(
                        level=IssueLevel.WARNING,
                        code="stale_local_version",
                        message=status.warning,
                        location=f"components.{component_id}",
                        component_id=component_id,
                    )
                )
        self._component_status = statuses
        self._local_warnings = tuple(local_warnings)
        self._options = tuple(self._build_option(model) for model in self.snapshot.enabled_models)

    def _check_component(self, component: ComponentSpec) -> ComponentLocalStatus:
        path = self.models_root / component.id / component.version
        if not path.is_dir():
            return ComponentLocalStatus(
                component.id, component.version, path, ready=False, reason="组件未下载"
            )
        manifest_path = path / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return ComponentLocalStatus(
                component.id,
                component.version,
                path,
                ready=False,
                reason="缺少完成标记 complete.json",
            )
        try:
            manifest = CompleteManifest.read(manifest_path)
        except (ValueError, OSError) as exc:
            return ComponentLocalStatus(
                component.id,
                component.version,
                path,
                ready=False,
                reason=f"完成标记无效：{exc}",
            )

        if manifest.component_id != component.id or manifest.version != component.version:
            return ComponentLocalStatus(
                component.id,
                component.version,
                path,
                ready=False,
                reason="完成标记的组件 ID 或版本与当前配置不匹配",
                manifest=manifest,
            )

        for item in manifest.files:
            parts = PurePosixPath(item.path).parts
            target = path.joinpath(*parts)
            try:
                if not target.is_file():
                    return ComponentLocalStatus(
                        component.id,
                        component.version,
                        path,
                        ready=False,
                        reason=f"缺少文件：{item.path}",
                        manifest=manifest,
                    )
                if target.stat().st_size != item.size:
                    return ComponentLocalStatus(
                        component.id,
                        component.version,
                        path,
                        ready=False,
                        reason=f"文件大小不符：{item.path}",
                        manifest=manifest,
                    )
            except OSError as exc:
                return ComponentLocalStatus(
                    component.id,
                    component.version,
                    path,
                    ready=False,
                    reason=f"无法检查文件 {item.path}：{exc}",
                    manifest=manifest,
                )

        warning: str | None = None
        declared = (
            component.modelscope
            if manifest.source == "modelscope"
            else component.huggingface
            if manifest.source == "huggingface"
            else None
        )
        if declared is not None and (declared.repo != manifest.repo or declared.revision != manifest.revision):
            warning = (
                f"组件 {component.id} 的本地完成标记来自 {manifest.source} 仓库 "
                f"{manifest.repo}@{manifest.revision}，与当前配置不一致；"
                "已按 version 判为本地，请确认内容等价并更新 version"
            )
        return ComponentLocalStatus(
            component.id,
            component.version,
            path,
            ready=True,
            manifest=manifest,
            warning=warning,
        )

    def _is_model_local(self, model: ModelSpec) -> bool:
        return all(
            self._component_status.get(component_id) is not None
            and self._component_status[component_id].ready
            for component_id in model.components
        )

    def _build_option(self, model: ModelSpec) -> ModelOption:
        is_local = self._is_model_local(model)
        return ModelOption(
            id=model.id,
            display_name=model.display_name,
            label=format_model_label(model.display_name, is_local),
            is_local=is_local,
            recommended=model.recommended,
            sort_order=model.sort_order,
        )

    def _option(self, model_id: str) -> ModelOption:
        for option in self._options:
            if option.id == model_id:
                return option
        raise ModelNotFoundError(f"当前模型清单中没有启用的模型：{model_id}")

    # ------------------------------------------------------------- selection

    def _require_model(self, model_id: str) -> ModelSpec:
        model = self.snapshot.get_enabled_model(model_id)
        if model is None:
            raise ModelNotFoundError(f"当前模型清单中没有启用的模型：{model_id}")
        return model

    def get_model(self, model_id: str) -> ModelSpec:
        """Return an enabled model by id or raise :class:`ModelNotFoundError`."""
        return self._require_model(model_id)

    def select_model(self, model_id: str) -> ModelOption:
        """Select any enabled model (local or not); UI handles download confirmation."""
        self._require_model(model_id)
        self._selected_model_id = model_id
        return self._option(model_id)

    def model_label(self, model_id: str) -> str:
        self._require_model(model_id)
        return self._option(model_id).label

    def is_model_local(self, model_id: str) -> bool:
        self._require_model(model_id)
        return self._option(model_id).is_local

    # ------------------------------------------------------------- local info

    def component_status(self, component_id: str) -> ComponentLocalStatus:
        try:
            return self._component_status[component_id]
        except KeyError as exc:
            raise KeyError(f"未知组件：{component_id}") from exc

    def missing_components(self, model_id: str) -> tuple[ComponentSpec, ...]:
        """Return the components of an enabled model that are not locally ready."""
        model = self._require_model(model_id)
        missing: list[ComponentSpec] = []
        for component_id in model.components:
            status = self._component_status.get(component_id)
            if status is None or not status.ready:
                component = self.snapshot.components.get(component_id)
                if component is None:  # should be impossible for a valid enabled model
                    raise ModelNotFoundError(f"模型 {model_id} 引用的组件不存在：{component_id}")
                missing.append(component)
        return tuple(missing)

    # ------------------------------------------------------------- downloads

    def estimate_download(self, model_id: str) -> InstallPlan:
        """Return a metadata-only install plan for the missing components.

        This may perform network metadata requests (no file bytes are
        downloaded) and is intended to be called from a background thread for
        the download confirmation dialog. Returns an empty ``InstallPlan`` when
        the model is already local. Raises :class:`ModelDownloadError` when the
        installer cannot build a plan (e.g. metadata unavailable / not
        supported by an injected fake).
        """
        self._require_model(model_id)
        missing = self.missing_components(model_id)
        if not missing:
            return InstallPlan(())
        build_plan = getattr(self._installer, "build_plan", None)
        if not callable(build_plan):
            raise ModelDownloadError("当前安装器不支持下载计划预估")
        try:
            return build_plan(missing)
        except ModelDownloadError:
            raise
        except Exception as exc:  # noqa: BLE001 - planner failures are shown as "size unknown"
            raise ModelDownloadError(f"无法估算下载大小：{exc}") from exc

    def download_model(
        self,
        model_id: str,
        *,
        cancel_event: Any = None,
        progress_callback: Callable[[DownloadProgressEvent], None] | None = None,
    ) -> DownloadResult:
        """Download only the missing components of an enabled model and refresh local state.

        Shared components that are already local are never included. After the
        installer returns, local status is rescanned and verified; if any
        required component is still not locally ready a :class:`ModelDownloadError`
        is raised so the caller cannot mark the model as usable prematurely.
        """
        self._require_model(model_id)
        missing = self.missing_components(model_id)
        if not missing:
            self.refresh_local()
            return DownloadResult(model_id=model_id, already_local=True, installed=())

        try:
            result = self._installer.install(
                missing,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
            )
        except DownloadCancelled:
            self.refresh_local()
            raise
        except Exception:
            # Failed installs must not leave stale local labels; rescan before propagating.
            self.refresh_local()
            raise

        self.refresh_local()
        still_missing = self.missing_components(model_id)
        if still_missing:
            names = ", ".join(c.id for c in still_missing)
            raise ModelDownloadError(f"组件安装完成后仍不完整：{names}")
        return DownloadResult(
            model_id=model_id,
            already_local=False,
            installed=tuple(result.installed),
        )


__all__ = [
    "LOCAL_LABEL_SUFFIX",
    "EMPTY_CATALOG_MESSAGE",
    "format_model_label",
    "ComponentLocalStatus",
    "ModelOption",
    "ReloadResult",
    "DownloadResult",
    "ModelManager",
]
