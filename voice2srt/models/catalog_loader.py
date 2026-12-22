"""Model catalog (``models.toml``) loading, validation, hot-reload and fallback.

The catalog is user-editable TOML. Parsing is split into two failure levels:

* **Fatal** (syntax error, unsupported ``schema_version``, malformed top-level
  structure, unreadable file): the whole reload fails and the previous valid
  snapshot is kept (or ``models.last_good.toml`` / the bundled template at
  startup). :class:`ModelCatalogError` is raised by the pure parser and
  converted into a fallback state by :class:`CatalogStore`.
* **Item-level** (bad component/model entry): only the offending entries are
  excluded, recorded as :class:`CatalogIssue` errors; other valid enabled
  models stay selectable.

Warnings (floating revisions, multiple recommended models, duplicate display
names) never block loading.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from voice2srt.core.errors import ModelCatalogError
from voice2srt.core.models import ComponentKind, ComponentSpec, ModelSpec, SourceSpec
from voice2srt.models.adapters import AdapterRegistry, builtin_adapter_registry

CATALOG_SCHEMA_VERSION = 1
CATALOG_FILENAME = "models.toml"
LAST_GOOD_FILENAME = "models.last_good.toml"
DEFAULT_TEMPLATE_RELATIVE = Path("resources") / "models.default.toml"

_COMPONENT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FLOATING_REVISIONS = frozenset({"main", "master", "head", "latest"})
_COMPONENT_KEYS = frozenset(
    {
        "kind",
        "adapter",
        "version",
        "repo_modelscope",
        "revision_modelscope",
        "repo_huggingface",
        "revision_huggingface",
    }
)
_MODEL_KEYS = frozenset(
    {"id", "display_name", "components", "enabled", "recommended", "sort_order"}
)
_TOP_LEVEL_KEYS = frozenset({"schema_version", "components", "models"})
_MISSING = object()


# ---------------------------------------------------------------------------
# Snapshot / issue types
# ---------------------------------------------------------------------------


class IssueLevel(StrEnum):
    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class CatalogIssue:
    """Structured error or warning produced while validating the catalog."""

    level: IssueLevel
    code: str
    message: str
    location: str = ""
    component_id: str | None = None
    model_id: str | None = None


@dataclass(frozen=True)
class CatalogSnapshot:
    """Immutable, validated view of an effective model catalog."""

    schema_version: int
    components: Mapping[str, ComponentSpec]
    models: tuple[ModelSpec, ...]  # valid models in file order (including disabled)
    enabled_models: tuple[ModelSpec, ...]  # dropdown entries, sorted
    default_model_id: str | None
    errors: tuple[CatalogIssue, ...] = ()
    warnings: tuple[CatalogIssue, ...] = ()
    fingerprint: str = ""
    origin: str = "user"  # "user" | "last_good" | "bundled_template"

    def get_component(self, component_id: str) -> ComponentSpec | None:
        return self.components.get(component_id)

    def get_model(self, model_id: str) -> ModelSpec | None:
        """Return a valid model (enabled or disabled) by id, or None."""
        for model in self.models:
            if model.id == model_id:
                return model
        return None

    def get_enabled_model(self, model_id: str) -> ModelSpec | None:
        for model in self.enabled_models:
            if model.id == model_id:
                return model
        return None

    @property
    def enabled_ids(self) -> tuple[str, ...]:
        return tuple(model.id for model in self.enabled_models)

    @property
    def has_issues(self) -> bool:
        return bool(self.errors or self.warnings)


@dataclass(frozen=True)
class CatalogState:
    """Result of a catalog load attempt, including fallback diagnostics."""

    snapshot: CatalogSnapshot
    config_error: str | None = None  # fatal error of the user's file, if any
    fallback_used: bool = False
    reloaded: bool = False  # whether the user file was re-read/parsed by this call
    user_fingerprint: str | None = None
    last_good_error: str | None = None


# ---------------------------------------------------------------------------
# Pure parser
# ---------------------------------------------------------------------------


def _issue(
    issues: list[CatalogIssue],
    level: IssueLevel,
    code: str,
    message: str,
    *,
    location: str = "",
    component_id: str | None = None,
    model_id: str | None = None,
) -> None:
    issues.append(
        CatalogIssue(
            level=level,
            code=code,
            message=message,
            location=location,
            component_id=component_id,
            model_id=model_id,
        )
    )


def _error(issues: list[CatalogIssue], code: str, message: str, **kwargs: Any) -> None:
    _issue(issues, IssueLevel.ERROR, code, message, **kwargs)


def _warning(issues: list[CatalogIssue], code: str, message: str, **kwargs: Any) -> None:
    _issue(issues, IssueLevel.WARNING, code, message, **kwargs)


def _parse_component(
    component_id: str,
    raw: Any,
    location: str,
    registry: AdapterRegistry,
    issues: list[CatalogIssue],
) -> ComponentSpec | None:
    errors_before = len(issues)

    if (
        not isinstance(component_id, str)
        or not _COMPONENT_ID_RE.match(component_id)
        or component_id in (".", "..")
    ):
        _error(
            issues,
            "invalid_component_id",
            f"组件 ID 只能包含字母、数字、'.'、'-'、'_'（不能是 '.' 或 '..'）：{component_id!r}",
            location=location,
            component_id=str(component_id),
        )
    if not isinstance(raw, dict):
        _error(
            issues,
            "invalid_component_table",
            "组件定义必须是表（[components.<id>]）",
            location=location,
            component_id=str(component_id),
        )
        return None

    unknown = set(raw) - _COMPONENT_KEYS
    if unknown:
        _error(
            issues,
            "unknown_component_key",
            f"组件包含未知字段：{', '.join(sorted(unknown))}",
            location=location,
            component_id=str(component_id),
        )

    kind: ComponentKind | None = None
    raw_kind = raw.get("kind")
    if raw_kind in (ComponentKind.ASR.value, ComponentKind.ALIGNER.value):
        kind = ComponentKind(raw_kind)
    else:
        _error(
            issues,
            "invalid_kind",
            f"kind 必须是 'asr' 或 'aligner'，当前为 {raw_kind!r}",
            location=f"{location}.kind",
            component_id=str(component_id),
        )

    adapter: str | None = None
    raw_adapter = raw.get("adapter")
    if not isinstance(raw_adapter, str) or not raw_adapter.strip():
        _error(
            issues,
            "missing_adapter",
            "缺少非空的 adapter 字段",
            location=f"{location}.adapter",
            component_id=str(component_id),
        )
    else:
        adapter = raw_adapter.strip()
        info = registry.get(adapter)
        if info is None:
            _error(
                issues,
                "unknown_adapter",
                f"适配器未注册：{adapter!r}（可用：{', '.join(registry.names()) or '无'}）",
                location=f"{location}.adapter",
                component_id=str(component_id),
            )
        elif kind is not None and info.kind != kind:
            _error(
                issues,
                "adapter_kind_mismatch",
                f"适配器 {adapter!r} 属于 {info.kind.value}，与组件 kind={kind.value!r} 不一致",
                location=f"{location}.kind",
                component_id=str(component_id),
            )

    version: str | None = None
    raw_version = raw.get("version")
    if not isinstance(raw_version, str) or not _VERSION_RE.match(raw_version):
        _error(
            issues,
            "invalid_version",
            "version 必须是非空字符串且只能包含字母、数字、'.'、'-'、'_'",
            location=f"{location}.version",
            component_id=str(component_id),
        )
    else:
        version = raw_version

    source_specs: dict[str, SourceSpec] = {}
    for source_name in ("modelscope", "huggingface"):
        repo_key = f"repo_{source_name}"
        revision_key = f"revision_{source_name}"
        repo_value = raw.get(repo_key, _MISSING)
        revision_value = raw.get(revision_key, _MISSING)
        if repo_value is _MISSING and revision_value is _MISSING:
            continue
        if repo_value is _MISSING or revision_value is _MISSING:
            _error(
                issues,
                "incomplete_source_pair",
                f"{source_name} 来源必须同时配置 {repo_key} 与 {revision_key}",
                location=location,
                component_id=str(component_id),
            )
            continue
        if not isinstance(repo_value, str) or not repo_value.strip():
            _error(
                issues,
                "invalid_source_field",
                f"{repo_key} 必须是非空字符串",
                location=f"{location}.{repo_key}",
                component_id=str(component_id),
            )
        if not isinstance(revision_value, str) or not revision_value.strip():
            _error(
                issues,
                "invalid_source_field",
                f"{revision_key} 必须是非空字符串",
                location=f"{location}.{revision_key}",
                component_id=str(component_id),
            )
        if (
            isinstance(repo_value, str)
            and repo_value.strip()
            and isinstance(revision_value, str)
            and revision_value.strip()
        ):
            source_specs[source_name] = SourceSpec(repo_value.strip(), revision_value.strip())

    if not source_specs and len(issues) == errors_before:
        _error(
            issues,
            "missing_source",
            "至少需要一组完整的来源配置（repo_modelscope+revision_modelscope 或 repo_huggingface+revision_huggingface）",
            location=location,
            component_id=str(component_id),
        )
    elif not source_specs and all(
        raw.get(f"repo_{s}", _MISSING) is _MISSING and raw.get(f"revision_{s}", _MISSING) is _MISSING
        for s in ("modelscope", "huggingface")
    ):
        _error(
            issues,
            "missing_source",
            "至少需要一组完整的来源配置",
            location=location,
            component_id=str(component_id),
        )

    if len(issues) > errors_before:
        return None

    assert kind is not None and adapter is not None and version is not None
    for source_name, spec in source_specs.items():
        if spec.revision.lower() in _FLOATING_REVISIONS:
            _warning(
                issues,
                "floating_revision",
                f"{source_name} 使用浮动引用 {spec.revision!r}，内容可能随上游变化；"
                "请固定 commit 并同步更换 version",
                location=f"{location}.revision_{source_name}",
                component_id=component_id,
            )

    return ComponentSpec(
        id=component_id,
        kind=kind,
        adapter=adapter,
        version=version,
        modelscope=source_specs.get("modelscope"),
        huggingface=source_specs.get("huggingface"),
    )


def _parse_model(
    index: int,
    raw: Any,
    components: Mapping[str, ComponentSpec],
    registry: AdapterRegistry,
    issues: list[CatalogIssue],
) -> ModelSpec | None:
    location = f"models[{index}]"
    errors_before = len(issues)
    raw_id = raw.get("id") if isinstance(raw, dict) else None
    model_id_for_issue = raw_id if isinstance(raw_id, str) and raw_id.strip() else None

    if not isinstance(raw, dict):
        _error(
            issues,
            "invalid_model_table",
            "模型条目必须是表（[[models]]）",
            location=location,
            model_id=model_id_for_issue,
        )
        return None

    unknown = set(raw) - _MODEL_KEYS
    if unknown:
        _error(
            issues,
            "unknown_model_key",
            f"模型包含未知字段：{', '.join(sorted(unknown))}",
            location=location,
            model_id=model_id_for_issue,
        )

    model_id: str | None = None
    raw_id_value = raw.get("id")
    if not isinstance(raw_id_value, str) or not raw_id_value.strip():
        _error(
            issues,
            "missing_model_id",
            "模型缺少非空字符串 id",
            location=f"{location}.id",
            model_id=None,
        )
    else:
        model_id = raw_id_value

    display_name: str | None = None
    raw_display = raw.get("display_name")
    if not isinstance(raw_display, str) or not raw_display.strip():
        _error(
            issues,
            "missing_display_name",
            "模型缺少非空字符串 display_name",
            location=f"{location}.display_name",
            model_id=model_id_for_issue,
        )
    else:
        display_name = raw_display

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        _error(
            issues,
            "invalid_enabled",
            "enabled 必须是布尔值",
            location=f"{location}.enabled",
            model_id=model_id_for_issue,
        )
        enabled = True

    recommended = raw.get("recommended", False)
    if not isinstance(recommended, bool):
        _error(
            issues,
            "invalid_recommended",
            "recommended 必须是布尔值",
            location=f"{location}.recommended",
            model_id=model_id_for_issue,
        )
        recommended = False

    sort_order = raw.get("sort_order", 100)
    if isinstance(sort_order, bool) or not isinstance(sort_order, int):
        _error(
            issues,
            "invalid_sort_order",
            "sort_order 必须是整数",
            location=f"{location}.sort_order",
            model_id=model_id_for_issue,
        )
        sort_order = 100

    raw_components = raw.get("components")
    resolved: list[ComponentSpec] = []
    if not isinstance(raw_components, list) or not raw_components:
        _error(
            issues,
            "empty_components",
            "components 必须是非空组件 ID 数组",
            location=f"{location}.components",
            model_id=model_id_for_issue,
        )
    else:
        seen_refs: set[str] = set()
        refs_complete = True
        for ref in raw_components:
            if not isinstance(ref, str) or not ref.strip():
                _error(
                    issues,
                    "invalid_component_ref",
                    f"components 中存在非法组件引用：{ref!r}",
                    location=f"{location}.components",
                    model_id=model_id_for_issue,
                )
                refs_complete = False
                continue
            if ref in seen_refs:
                _error(
                    issues,
                    "duplicate_component_ref",
                    f"components 重复引用组件 {ref!r}",
                    location=f"{location}.components",
                    model_id=model_id_for_issue,
                )
                refs_complete = False
                continue
            seen_refs.add(ref)
            component = components.get(ref)
            if component is None:
                _error(
                    issues,
                    "missing_or_invalid_component",
                    f"引用的组件不存在或定义无效：{ref!r}",
                    location=f"{location}.components",
                    model_id=model_id_for_issue,
                )
                refs_complete = False
                continue
            resolved.append(component)

        if refs_complete and len(resolved) == len(raw_components):
            asr_components = [c for c in resolved if c.kind is ComponentKind.ASR]
            aligner_components = [c for c in resolved if c.kind is ComponentKind.ALIGNER]
            if len(asr_components) != 1:
                _error(
                    issues,
                    "asr_count",
                    f"模型必须恰好包含 1 个 ASR 组件，当前为 {len(asr_components)} 个",
                    location=f"{location}.components",
                    model_id=model_id_for_issue,
                )
            else:
                asr_info = registry.get(asr_components[0].adapter)
                needs_aligner = True if asr_info is None else asr_info.requires_aligner
                if needs_aligner and len(aligner_components) != 1:
                    _error(
                        issues,
                        "aligner_count",
                        f"适配器 {asr_components[0].adapter!r} 需要恰好 1 个对齐组件，当前为 {len(aligner_components)} 个",
                        location=f"{location}.components",
                        model_id=model_id_for_issue,
                    )
                elif not needs_aligner and len(aligner_components) > 1:
                    _error(
                        issues,
                        "aligner_count",
                        f"模型最多包含 1 个对齐组件，当前为 {len(aligner_components)} 个",
                        location=f"{location}.components",
                        model_id=model_id_for_issue,
                    )

    if len(issues) > errors_before:
        return None
    assert model_id is not None and display_name is not None
    return ModelSpec(
        id=model_id,
        display_name=display_name,
        components=tuple(raw_components),
        enabled=enabled,
        recommended=recommended,
        sort_order=sort_order,
    )


def load_catalog_text(
    text: str,
    *,
    registry: AdapterRegistry | None = None,
    origin: str = "user",
    fingerprint: str | None = None,
) -> CatalogSnapshot:
    """Parse and validate catalog TOML text.

    Raises :class:`ModelCatalogError` for fatal errors. Item-level errors and
    warnings are returned inside the snapshot.
    """
    if not isinstance(text, str):
        raise ModelCatalogError("模型配置内容必须是字符串")
    active_registry = registry if registry is not None else builtin_adapter_registry()

    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ModelCatalogError(f"models.toml 语法错误：{exc}") from exc

    if not isinstance(data, dict):
        raise ModelCatalogError("models.toml 顶层必须是表")

    unknown_top = set(data) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ModelCatalogError(f"models.toml 包含未知顶层字段：{', '.join(sorted(unknown_top))}")

    if "schema_version" not in data:
        raise ModelCatalogError("models.toml 缺少 schema_version")
    schema_version = data["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ModelCatalogError("schema_version 必须是整数")
    if schema_version != CATALOG_SCHEMA_VERSION:
        raise ModelCatalogError(
            f"不支持的 schema_version：{schema_version}（当前支持 {CATALOG_SCHEMA_VERSION}）"
        )

    raw_components = data.get("components", {})
    if not isinstance(raw_components, dict):
        raise ModelCatalogError("[components] 必须是表")

    raw_models = data.get("models", [])
    if not isinstance(raw_models, list):
        raise ModelCatalogError("models 必须是表数组（[[models]]）")

    issues: list[CatalogIssue] = []
    components: dict[str, ComponentSpec] = {}
    for component_id, raw in raw_components.items():
        location = f"components.{component_id}"
        component = _parse_component(component_id, raw, location, active_registry, issues)
        if component is not None:
            components[component_id] = component

    valid_models: list[ModelSpec] = []
    seen_model_ids: set[str] = set()
    for index, raw in enumerate(raw_models):
        raw_id = raw.get("id") if isinstance(raw, dict) else None
        if isinstance(raw_id, str) and raw_id.strip():
            if raw_id in seen_model_ids:
                _error(
                    issues,
                    "duplicate_model_id",
                    f"模型 id 重复：{raw_id!r}（保留首次出现的条目，后续条目被排除）",
                    location=f"models[{index}].id",
                    model_id=raw_id,
                )
                continue
            seen_model_ids.add(raw_id)
        model = _parse_model(index, raw, components, active_registry, issues)
        if model is not None:
            valid_models.append(model)

    enabled_sorted = tuple(
        sorted((m for m in valid_models if m.enabled), key=lambda m: m.sort_order)
    )

    recommended = [m for m in enabled_sorted if m.recommended]
    if len(recommended) > 1:
        _warning(
            issues,
            "multiple_recommended",
            "多个启用模型设置了 recommended=true（"
            + ", ".join(m.id for m in recommended)
            + f"），默认模型取排序最靠前的 {recommended[0].id}",
            location="models",
            model_id=recommended[0].id,
        )
    default_model_id = recommended[0].id if recommended else (enabled_sorted[0].id if enabled_sorted else None)

    by_display_name: dict[str, list[str]] = {}
    for model in enabled_sorted:
        by_display_name.setdefault(model.display_name, []).append(model.id)
    for display_name, ids in by_display_name.items():
        if len(ids) > 1:
            _warning(
                issues,
                "duplicate_display_name",
                f"多个启用模型显示名相同：{display_name!r}（{', '.join(ids)}）",
                location="models",
            )

    if fingerprint is None:
        fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return CatalogSnapshot(
        schema_version=schema_version,
        components=MappingProxyType(components),
        models=tuple(valid_models),
        enabled_models=enabled_sorted,
        default_model_id=default_model_id,
        errors=tuple(issue for issue in issues if issue.level is IssueLevel.ERROR),
        warnings=tuple(issue for issue in issues if issue.level is IssueLevel.WARNING),
        fingerprint=fingerprint,
        origin=origin,
    )


# ---------------------------------------------------------------------------
# Serialization for last-known-good snapshots
# ---------------------------------------------------------------------------


def _toml_string(value: str) -> str:
    # JSON basic-string escapes are valid TOML basic-string escapes for the
    # characters allowed here (quotes, backslash, control characters).
    return json.dumps(value, ensure_ascii=False)


def serialize_catalog(snapshot: CatalogSnapshot) -> str:
    """Serialize the effective parts of a snapshot back to normalized TOML.

    Used for ``models.last_good.toml`` so the recovery copy contains only
    valid components/models (no invalid entries). The output round-trips
    through :func:`load_catalog_text` to an equivalent snapshot.
    """
    lines: list[str] = [f"schema_version = {snapshot.schema_version}", ""]
    for component_id, component in snapshot.components.items():
        # Component ids may contain dots (e.g. "qwen3-asr-1.7b"), so the table
        # key must be quoted; otherwise TOML parses it as a dotted nested key.
        lines.append(f"[components.{_toml_string(component_id)}]")
        lines.append(f"kind = {_toml_string(component.kind.value)}")
        lines.append(f"adapter = {_toml_string(component.adapter)}")
        lines.append(f"version = {_toml_string(component.version)}")
        if component.modelscope is not None:
            lines.append(f"repo_modelscope = {_toml_string(component.modelscope.repo)}")
            lines.append(f"revision_modelscope = {_toml_string(component.modelscope.revision)}")
        if component.huggingface is not None:
            lines.append(f"repo_huggingface = {_toml_string(component.huggingface.repo)}")
            lines.append(f"revision_huggingface = {_toml_string(component.huggingface.revision)}")
        lines.append("")

    for model in snapshot.models:
        lines.append("[[models]]")
        lines.append(f"id = {_toml_string(model.id)}")
        lines.append(f"display_name = {_toml_string(model.display_name)}")
        lines.append(
            "components = [" + ", ".join(_toml_string(c) for c in model.components) + "]"
        )
        lines.append(f"enabled = {'true' if model.enabled else 'false'}")
        lines.append(f"recommended = {'true' if model.recommended else 'false'}")
        lines.append(f"sort_order = {model.sort_order}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Template / lifecycle
# ---------------------------------------------------------------------------


def bundled_template_path() -> Path:
    """Locate the read-only default catalog template shipped with the app."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / DEFAULT_TEMPLATE_RELATIVE)
    candidates.append(Path(__file__).resolve().parents[2] / DEFAULT_TEMPLATE_RELATIVE)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise ModelCatalogError(f"找不到内置默认模型清单模板：{searched}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically via a same-directory temp file (caller handles OSError)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class CatalogStore:
    """Owns the user ``models.toml`` lifecycle and hot-reload/fallback behavior."""

    def __init__(
        self,
        user_config_path: Path | str,
        last_good_path: Path | str,
        *,
        template_path: Path | str | None = None,
        registry: AdapterRegistry | None = None,
    ) -> None:
        self.user_config_path = Path(user_config_path)
        self.last_good_path = Path(last_good_path)
        self.template_path = (
            Path(template_path) if template_path is not None else bundled_template_path()
        )
        self.registry = registry if registry is not None else builtin_adapter_registry()

        self._state: CatalogState | None = None
        self._active_snapshot: CatalogSnapshot | None = None
        self._last_checked_fingerprint: str | None = None

    @property
    def current_state(self) -> CatalogState | None:
        return self._state

    def ensure_seeded(self) -> None:
        """Create the user catalog from the bundled template when it is missing."""
        if self.user_config_path.exists():
            return
        if not self.template_path.is_file():
            raise ModelCatalogError(f"找不到默认模型清单模板：{self.template_path}")
        try:
            template_bytes = self.template_path.read_bytes()
            _atomic_write_bytes(self.user_config_path, template_bytes)
        except OSError as exc:
            raise ModelCatalogError(
                f"无法生成用户模型配置 {self.user_config_path}：{exc}"
            ) from exc

    def load(self, *, force: bool = False) -> CatalogState:
        """Load the user catalog, hot-reloading only when its content changed.

        Returns a :class:`CatalogState`; fatal errors fall back to the last
        valid snapshot (in memory, then ``models.last_good.toml``, then the
        bundled template) and are reported through ``config_error``.
        """
        self.ensure_seeded()

        try:
            raw_bytes = self.user_config_path.read_bytes()
        except OSError as exc:
            return self._fallback_state(
                f"无法读取模型配置 {self.user_config_path}：{exc}", fingerprint=None
            )

        fingerprint = hashlib.sha256(raw_bytes).hexdigest()
        if (
            not force
            and self._state is not None
            and fingerprint is not None
            and fingerprint == self._last_checked_fingerprint
        ):
            return replace(self._state, reloaded=False)

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return self._fallback_state(f"模型配置文件不是有效的 UTF-8：{exc}", fingerprint=fingerprint)

        try:
            snapshot = load_catalog_text(
                text,
                registry=self.registry,
                origin="user",
                fingerprint=fingerprint,
            )
        except ModelCatalogError as exc:
            return self._fallback_state(str(exc), fingerprint=fingerprint)

        last_good_error = self._write_last_good(snapshot)
        state = CatalogState(
            snapshot=snapshot,
            config_error=None,
            fallback_used=False,
            reloaded=True,
            user_fingerprint=fingerprint,
            last_good_error=last_good_error,
        )
        self._active_snapshot = snapshot
        self._last_checked_fingerprint = fingerprint
        self._state = state
        return state

    # -- internal helpers -------------------------------------------------

    def _fallback_state(self, message: str, *, fingerprint: str | None) -> CatalogState:
        fallback = self._active_snapshot
        if fallback is None:
            fallback = self._load_last_good()
        if fallback is None:
            fallback = self._load_bundled_template()
        state = CatalogState(
            snapshot=fallback,
            config_error=message,
            fallback_used=True,
            reloaded=True,
            user_fingerprint=fingerprint,
            last_good_error=None,
        )
        # Only dedupe by fingerprint when the file was actually readable.
        self._last_checked_fingerprint = fingerprint
        self._state = state
        return state

    def _load_bundled_template(self) -> CatalogSnapshot:
        if not self.template_path.is_file():
            raise ModelCatalogError(f"找不到默认模型清单模板：{self.template_path}")
        try:
            raw_bytes = self.template_path.read_bytes()
            text = raw_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ModelCatalogError(f"无法读取默认模型清单模板 {self.template_path}：{exc}") from exc
        return load_catalog_text(
            text,
            registry=self.registry,
            origin="bundled_template",
            fingerprint=hashlib.sha256(raw_bytes).hexdigest(),
        )

    def _load_last_good(self) -> CatalogSnapshot | None:
        if not self.last_good_path.is_file():
            return None
        try:
            raw_bytes = self.last_good_path.read_bytes()
            text = raw_bytes.decode("utf-8")
            return load_catalog_text(
                text,
                registry=self.registry,
                origin="last_good",
                fingerprint=hashlib.sha256(raw_bytes).hexdigest(),
            )
        except (OSError, UnicodeDecodeError, ModelCatalogError):
            return None

    def _write_last_good(self, snapshot: CatalogSnapshot) -> str | None:
        data = serialize_catalog(snapshot).encode("utf-8")
        try:
            _atomic_write_bytes(self.last_good_path, data)
        except OSError as exc:
            return f"无法写入上次有效模型配置 {self.last_good_path}：{exc}"
        return None


__all__ = [
    "CATALOG_SCHEMA_VERSION",
    "CATALOG_FILENAME",
    "LAST_GOOD_FILENAME",
    "IssueLevel",
    "CatalogIssue",
    "CatalogSnapshot",
    "CatalogState",
    "CatalogStore",
    "load_catalog_text",
    "serialize_catalog",
    "bundled_template_path",
]
