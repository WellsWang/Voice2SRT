"""Registry of inference adapter names used by ``models.toml``.

M2 only needs adapter metadata (kind and whether an ASR adapter requires a
separate aligner) for catalog validation. M5 will attach concrete local
engine factories to these registered names; adding a new architecture then
means implementing and registering an adapter once, after which any number
of compatible checkpoints can be added through ``models.toml`` alone.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice2srt.core.errors import ModelLoadError
from voice2srt.core.models import ComponentKind


@dataclass(frozen=True)
class AdapterInfo:
    """Declarative capability metadata for a registered adapter name."""

    name: str
    kind: ComponentKind
    requires_aligner: bool = False
    description: str = ""


class AdapterRegistry:
    """Mutable registry used while assembling the catalog validation context."""

    def __init__(self, adapters: Iterable[AdapterInfo] = ()) -> None:
        self._adapters: dict[str, AdapterInfo] = {}
        for info in adapters:
            self.register(info)

    def register(self, info: AdapterInfo, *, replace: bool = False) -> None:
        if not isinstance(info, AdapterInfo):
            raise TypeError("info must be an AdapterInfo")
        if not info.name or not info.name.strip():
            raise ValueError("adapter name must be non-empty")
        if not isinstance(info.kind, ComponentKind):
            raise TypeError("adapter kind must be a ComponentKind")
        if info.name in self._adapters and not replace:
            raise ValueError(f"adapter already registered: {info.name}")
        self._adapters[info.name] = info

    def get(self, name: str) -> AdapterInfo | None:
        return self._adapters.get(name)

    def is_registered(self, name: str) -> bool:
        return name in self._adapters

    def names(self) -> tuple[str, ...]:
        return tuple(self._adapters)

    def infos(self) -> tuple[AdapterInfo, ...]:
        return tuple(self._adapters.values())

    def copy(self) -> "AdapterRegistry":
        return AdapterRegistry(self._adapters.values())

    def __contains__(self, name: object) -> bool:
        return name in self._adapters


def builtin_adapter_registry() -> AdapterRegistry:
    """Return a fresh registry containing the adapters shipped in v1.

    Concrete engines are implemented in M5; until then the names are still
    valid for catalog validation and download management.
    """

    return AdapterRegistry(
        [
            AdapterInfo(
                name="qwen3_asr",
                kind=ComponentKind.ASR,
                requires_aligner=True,
                description="Qwen3-ASR local Transformers engine (M5)",
            ),
            AdapterInfo(
                name="qwen3_forced_aligner",
                kind=ComponentKind.ALIGNER,
                requires_aligner=False,
                description="Qwen3-ForcedAligner local engine (M5)",
            ),
        ]
    )


def create_asr_adapter(adapter_name: str, model_dir: Path | str, **kwargs: Any) -> Any:
    """Create an unloaded local ASR adapter by registry adapter name.

    Imports concrete adapters lazily so catalog validation and UI startup do
    not pull in torch/transformers.
    """
    if adapter_name == "qwen3_asr":
        from voice2srt.asr.qwen3 import Qwen3AsrAdapter

        return Qwen3AsrAdapter(model_dir, **kwargs)
    raise ModelLoadError(f"未实现或未知的 ASR 适配器：{adapter_name!r}")


def create_aligner_adapter(adapter_name: str, model_dir: Path | str, **kwargs: Any) -> Any:
    """Create an unloaded local forced-aligner adapter by registry adapter name."""
    if adapter_name == "qwen3_forced_aligner":
        from voice2srt.align.qwen3 import Qwen3ForcedAlignerAdapter

        return Qwen3ForcedAlignerAdapter(model_dir, **kwargs)
    raise ModelLoadError(f"未实现或未知的对齐适配器：{adapter_name!r}")


__all__ = [
    "AdapterInfo",
    "AdapterRegistry",
    "builtin_adapter_registry",
    "create_asr_adapter",
    "create_aligner_adapter",
]
