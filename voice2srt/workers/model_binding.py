"""Resolve a selected model from ModelManager into local component paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from voice2srt.core.errors import ModelLoadError, ModelNotFoundError
from voice2srt.core.models import ComponentKind

if TYPE_CHECKING:
    from voice2srt.models.manager import ModelManager


@dataclass(frozen=True)
class BoundComponent:
    id: str
    kind: ComponentKind
    adapter: str
    version: str
    model_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_dir", Path(self.model_dir))


@dataclass(frozen=True)
class BoundModel:
    model_id: str
    display_name: str
    components: tuple[BoundComponent, ...]
    asr: BoundComponent
    aligner: BoundComponent | None


def bind_model(manager: "ModelManager", model_id: str) -> BoundModel:
    """Resolve enabled model components to their verified local directories."""
    model = manager.get_model(model_id)
    components: list[BoundComponent] = []
    for component_id in model.components:
        spec = manager.snapshot.get_component(component_id)
        if spec is None:
            raise ModelNotFoundError(f"模型 {model_id} 引用的组件不存在：{component_id}")
        status = manager.component_status(component_id)
        if not status.ready:
            reason = status.reason or "本地组件不完整"
            raise ModelNotFoundError(
                f"模型 {model.display_name} 的组件 {component_id} 未在本地就绪：{reason}"
            )
        if not status.path.is_dir():
            raise ModelLoadError(f"模型组件目录不存在：{status.path}")
        components.append(
            BoundComponent(
                id=spec.id,
                kind=spec.kind,
                adapter=spec.adapter,
                version=spec.version,
                model_dir=status.path,
            )
        )
    asr_components = [item for item in components if item.kind == ComponentKind.ASR]
    if len(asr_components) != 1:
        raise ModelLoadError(f"模型 {model_id} 必须包含恰好一个 ASR 组件，当前为 {len(asr_components)} 个")
    aligner_components = [item for item in components if item.kind == ComponentKind.ALIGNER]
    if len(aligner_components) > 1:
        raise ModelLoadError(f"模型 {model_id} 最多包含一个对齐组件，当前为 {len(aligner_components)} 个")
    return BoundModel(
        model_id=model.id,
        display_name=model.display_name,
        components=tuple(components),
        asr=asr_components[0],
        aligner=aligner_components[0] if aligner_components else None,
    )


__all__ = ["BoundComponent", "BoundModel", "bind_model"]
