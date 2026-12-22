from __future__ import annotations

import json
from pathlib import Path

from voice2srt.config import AppPaths
from voice2srt.core.models import ComponentKind
from voice2srt.models.adapters import AdapterInfo, AdapterRegistry, builtin_adapter_registry
from voice2srt.models.catalog_loader import bundled_template_path

DEFAULT_TEMPLATE_TEXT = bundled_template_path().read_text(encoding="utf-8")


def make_paths(tmp_path: Path) -> AppPaths:
    """Isolated AppPaths rooted in a pytest temp directory."""
    config_dir = tmp_path / "userdata" / "apdata" / "Voice2SRT"
    local_root = tmp_path / "userdata" / "local" / "Voice2SRT"
    return AppPaths(
        app_name="Voice2SRT",
        config_dir=config_dir,
        models_dir=local_root / "models",
        logs_dir=local_root / "logs",
        temp_dir=local_root / "temp",
    )


def registry_with_fake_adapters() -> AdapterRegistry:
    """Built-in adapters plus test adapters, including a native-timestamp ASR."""
    registry = builtin_adapter_registry()
    registry.register(
        AdapterInfo(
            name="fake_asr_native",
            kind=ComponentKind.ASR,
            requires_aligner=False,
            description="test ASR without separate aligner",
        )
    )
    registry.register(
        AdapterInfo(
            name="fake_aligner",
            kind=ComponentKind.ALIGNER,
            requires_aligner=False,
            description="test aligner",
        )
    )
    return registry


# Minimal catalog pieces used by parser tests. Component ids with dots are
# quoted in TOML table headers, matching resources/models.default.toml.
BASE_COMPONENTS = """
[components."asr-a"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/asr-a"
revision_modelscope = "ms-a"
repo_huggingface = "org/asr-a-hf"
revision_huggingface = "hf-a"

[components."asr-b"]
kind = "asr"
adapter = "qwen3_asr"
version = "v2"
repo_modelscope = "org/asr-b"
revision_modelscope = "ms-b"

[components."aligner-a"]
kind = "aligner"
adapter = "qwen3_forced_aligner"
version = "v1"
repo_modelscope = "org/aligner-a"
revision_modelscope = "ms-aligner"
"""

NATIVE_ASR_COMPONENT = """
[components."native-asr"]
kind = "asr"
adapter = "fake_asr_native"
version = "v1"
repo_modelscope = "org/native"
revision_modelscope = "ms-native"
"""


def make_catalog(models: str, *, components: str = BASE_COMPONENTS, schema_version: int = 1) -> str:
    return f"schema_version = {schema_version}\n{components}\n{models}"


def model_block(
    model_id: str,
    display_name: str,
    components: list[str],
    *,
    enabled: bool | None = True,
    recommended: bool | None = False,
    sort_order: int | None = 100,
    extra_fields: str = "",
) -> str:
    def q(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = ["[[models]]", f"id = {q(model_id)}", f"display_name = {q(display_name)}"]
    comps = ", ".join(q(c) for c in components)
    lines.append(f"components = [{comps}]")
    if enabled is not None:
        lines.append(f"enabled = {'true' if enabled else 'false'}")
    if recommended is not None:
        lines.append(f"recommended = {'true' if recommended else 'false'}")
    if sort_order is not None:
        lines.append(f"sort_order = {sort_order}")
    if extra_fields:
        lines.append(extra_fields)
    return "\n".join(lines) + "\n"
