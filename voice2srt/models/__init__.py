"""Configuration-driven model catalog, local status and installation."""

from __future__ import annotations

from voice2srt.models.adapters import AdapterInfo, AdapterRegistry, builtin_adapter_registry
from voice2srt.models.catalog_loader import (
    CATALOG_SCHEMA_VERSION,
    CatalogIssue,
    CatalogSnapshot,
    CatalogState,
    CatalogStore,
    IssueLevel,
    bundled_template_path,
    load_catalog_text,
    serialize_catalog,
)
from voice2srt.models.installer import (
    ComponentInstaller,
    ComponentDownloadPlan,
    InstalledComponent,
    InstallPlan,
    InstallResult,
    ModelInstaller,
)
from voice2srt.models.manager import (
    ComponentLocalStatus,
    DownloadResult,
    ModelManager,
    ModelOption,
    ReloadResult,
    format_model_label,
)
from voice2srt.models.manifest import CompleteManifest, ManifestFile, MANIFEST_FILENAME

__all__ = [
    "AdapterInfo",
    "AdapterRegistry",
    "builtin_adapter_registry",
    "CATALOG_SCHEMA_VERSION",
    "IssueLevel",
    "CatalogIssue",
    "CatalogSnapshot",
    "CatalogState",
    "CatalogStore",
    "bundled_template_path",
    "load_catalog_text",
    "serialize_catalog",
    "ComponentInstaller",
    "ComponentDownloadPlan",
    "InstallPlan",
    "InstalledComponent",
    "InstallResult",
    "ModelInstaller",
    "CompleteManifest",
    "ManifestFile",
    "MANIFEST_FILENAME",
    "ComponentLocalStatus",
    "DownloadResult",
    "ModelManager",
    "ModelOption",
    "ReloadResult",
    "format_model_label",
]
