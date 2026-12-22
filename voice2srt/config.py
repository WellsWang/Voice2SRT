"""Application runtime configuration and user paths.

The model catalog (``models.toml``) is a separate user-editable file and is
implemented in M2. This module only handles runtime parameters (pause
thresholds, chunking, layout limits, download preferences) and filesystem
locations under ``%APPDATA%`` / ``%LOCALAPPDATA%``.
"""

from __future__ import annotations

import math
import os
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from voice2srt.core.errors import ConfigError

APP_NAME = "Voice2SRT"
SAMPLE_RATE = 16_000
DOWNLOAD_SOURCES = ("modelscope", "huggingface")

_SETTINGS_TOP_KEYS = frozenset(
    {
        "sample_rate",
        "keep_punctuation_default",
        "offline_inference",
        "pause",
        "chunking",
        "vad",
        "layout",
        "download",
        "cuda_runtime_dir",
    }
)
_PAUSE_KEYS = frozenset({"sentence_s", "clause_s", "min_silence_ratio"})
_CHUNKING_KEYS = frozenset({"target_s", "max_s"})
_VAD_KEYS = frozenset(
    {
        "threshold",
        "smoothing_window_frames",
        "min_speech_ms",
        "min_silence_ms",
    }
)
_LAYOUT_KEYS = frozenset(
    {
        "max_cue_duration_s",
        "max_lines",
        "cjk_line_width",
        "latin_line_width",
        "cjk_cps_warn",
        "latin_cps_warn",
        "split_on_punctuation",
        "single_line",
    }
)
_DOWNLOAD_KEYS = frozenset({"source_order", "retries_per_source", "reserve_mb"})


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} 必须是布尔值")
    return value


def _require_number(name: str, value: Any) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数字")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限数字")
    return value


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数")
    return value


@dataclass(frozen=True)
class AppPaths:
    """User-level directories used by the application at runtime."""

    app_name: str
    config_dir: Path
    models_dir: Path
    logs_dir: Path
    temp_dir: Path

    @classmethod
    def for_user(
        cls,
        app_name: str = APP_NAME,
        *,
        env: Mapping[str, str] | None = None,
    ) -> "AppPaths":
        """Build default paths from environment variables (injectable for tests)."""
        source = os.environ if env is None else env
        home = Path(source.get("USERPROFILE") or Path.home())
        roaming = source.get("APPDATA")
        local = source.get("LOCALAPPDATA")

        if roaming:
            config_dir = Path(roaming) / app_name
        else:
            config_dir = home / ".config" / app_name

        if local:
            data_root = Path(local) / app_name
            models_dir = data_root / "models"
            logs_dir = data_root / "logs"
            temp_dir = data_root / "temp"
        else:
            xdg_data = Path(source.get("XDG_DATA_HOME") or (home / ".local" / "share"))
            models_dir = xdg_data / app_name / "models"
            logs_dir = xdg_data / app_name / "logs"
            temp_dir = Path(tempfile.gettempdir()) / app_name

        return cls(
            app_name=app_name,
            config_dir=config_dir,
            models_dir=models_dir,
            logs_dir=logs_dir,
            temp_dir=temp_dir,
        )

    @property
    def settings_path(self) -> Path:
        return self.config_dir / "settings.toml"

    @property
    def models_config_path(self) -> Path:
        return self.config_dir / "models.toml"

    @property
    def last_good_models_path(self) -> Path:
        return self.config_dir / "models.last_good.toml"

    def ensure_directories(self) -> None:
        """Create config/models/logs/temp directories, raising ConfigError on failure."""
        for directory in (self.config_dir, self.models_dir, self.logs_dir, self.temp_dir):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ConfigError(f"无法创建应用目录 {directory}：{exc}") from exc
            if not directory.is_dir():
                raise ConfigError(f"应用目录路径不是目录：{directory}")


@dataclass(frozen=True)
class PauseConfig:
    """Pause classification thresholds (design 7.3, 9.1)."""

    sentence_s: float = 0.65
    clause_s: float = 0.25
    min_silence_ratio: float = 0.50

    def __post_init__(self) -> None:
        _require_number("pause.sentence_s", self.sentence_s)
        _require_number("pause.clause_s", self.clause_s)
        _require_number("pause.min_silence_ratio", self.min_silence_ratio)
        if self.clause_s <= 0:
            raise ValueError("pause.clause_s 必须大于 0")
        if self.sentence_s <= self.clause_s:
            raise ValueError("pause.sentence_s 必须大于 pause.clause_s")
        if not 0.0 <= self.min_silence_ratio <= 1.0:
            raise ValueError("pause.min_silence_ratio 必须在 0 到 1 之间")


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk planning limits (design 7.1)."""

    target_s: float = 30.0
    max_s: float = 60.0

    def __post_init__(self) -> None:
        _require_number("chunking.target_s", self.target_s)
        _require_number("chunking.max_s", self.max_s)
        if self.target_s <= 0:
            raise ValueError("chunking.target_s 必须大于 0")
        if self.max_s < self.target_s:
            raise ValueError("chunking.max_s 不能小于 chunking.target_s")
        if self.max_s > 300.0:
            raise ValueError("chunking.max_s 不能超过 300 秒（对齐器单次上限 5 分钟）")


@dataclass(frozen=True)
class VadConfig:
    """Silero VAD thresholds and smoothing (design 7.2).

    Frame-level probabilities (512 samples / 32 ms at 16 kHz) are smoothed
    with a short centered moving average; frames below ``threshold`` are
    silent. ``min_speech_ms`` drops very short blips and ``min_silence_ms``
    controls how short a silent gap must be before speech is split.
    """

    threshold: float = 0.5
    smoothing_window_frames: int = 5
    min_speech_ms: int = 250
    min_silence_ms: int = 100

    def __post_init__(self) -> None:
        _require_number("vad.threshold", self.threshold)
        _require_int("vad.smoothing_window_frames", self.smoothing_window_frames)
        _require_int("vad.min_speech_ms", self.min_speech_ms)
        _require_int("vad.min_silence_ms", self.min_silence_ms)
        if not 0.0 < float(self.threshold) < 1.0:
            raise ValueError("vad.threshold 必须在 0 到 1 之间（不含端点）")
        if self.smoothing_window_frames < 1:
            raise ValueError("vad.smoothing_window_frames 必须至少为 1")
        if self.min_speech_ms < 0:
            raise ValueError("vad.min_speech_ms 不能为负")
        if self.min_silence_ms < 0:
            raise ValueError("vad.min_silence_ms 不能为负")


@dataclass(frozen=True)
class LayoutConfig:
    """Subtitle cue/layout limits (design 10.2)."""

    max_cue_duration_s: float = 6.0
    max_lines: int = 2
    cjk_line_width: int = 16
    latin_line_width: int = 42
    cjk_cps_warn: float = 9.0
    latin_cps_warn: float = 17.0
    split_on_punctuation: bool = True
    single_line: bool = True

    def __post_init__(self) -> None:
        _require_number("layout.max_cue_duration_s", self.max_cue_duration_s)
        _require_int("layout.max_lines", self.max_lines)
        _require_int("layout.cjk_line_width", self.cjk_line_width)
        _require_int("layout.latin_line_width", self.latin_line_width)
        _require_number("layout.cjk_cps_warn", self.cjk_cps_warn)
        _require_number("layout.latin_cps_warn", self.latin_cps_warn)
        _require_bool("layout.split_on_punctuation", self.split_on_punctuation)
        _require_bool("layout.single_line", self.single_line)
        if self.max_cue_duration_s <= 0:
            raise ValueError("layout.max_cue_duration_s 必须大于 0")
        if self.max_lines < 1:
            raise ValueError("layout.max_lines 必须至少为 1")
        if self.cjk_line_width <= 0 or self.latin_line_width <= 0:
            raise ValueError("layout 行宽必须大于 0")
        if self.cjk_cps_warn <= 0 or self.latin_cps_warn <= 0:
            raise ValueError("layout 阅读速度阈值必须大于 0")


@dataclass(frozen=True)
class DownloadConfig:
    """Model download preferences (design 5.9)."""

    source_order: tuple[str, ...] = DOWNLOAD_SOURCES
    retries_per_source: int = 3
    reserve_mb: int = 512

    def __post_init__(self) -> None:
        if not isinstance(self.source_order, (list, tuple)):
            raise ValueError("download.source_order 必须是来源名称数组")
        order = tuple(self.source_order)
        if not order:
            raise ValueError("download.source_order 不能为空")
        if any(not isinstance(source, str) or source not in DOWNLOAD_SOURCES for source in order):
            raise ValueError(
                "download.source_order 只能包含 " + "、".join(DOWNLOAD_SOURCES)
            )
        if len(set(order)) != len(order):
            raise ValueError("download.source_order 不能包含重复来源")
        object.__setattr__(self, "source_order", order)
        _require_int("download.retries_per_source", self.retries_per_source)
        _require_int("download.reserve_mb", self.reserve_mb)
        if self.retries_per_source < 0:
            raise ValueError("download.retries_per_source 不能为负")
        if self.reserve_mb < 0:
            raise ValueError("download.reserve_mb 不能为负")


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration with design-document defaults."""

    sample_rate: int = SAMPLE_RATE
    pause: PauseConfig = field(default_factory=PauseConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    keep_punctuation_default: bool = True
    offline_inference: bool = True
    cuda_runtime_dir: str = ""
    paths: AppPaths = field(default_factory=AppPaths.for_user)

    def __post_init__(self) -> None:
        _require_int("sample_rate", self.sample_rate)
        if self.sample_rate != SAMPLE_RATE:
            raise ValueError(f"sample_rate 在首版固定为 {SAMPLE_RATE} Hz")
        _require_bool("keep_punctuation_default", self.keep_punctuation_default)
        _require_bool("offline_inference", self.offline_inference)
        if not isinstance(self.cuda_runtime_dir, str):
            raise ValueError("cuda_runtime_dir 必须是字符串")
        if not isinstance(self.paths, AppPaths):
            raise ValueError("paths 必须是 AppPaths")


def _read_section(data: Mapping[str, Any], name: str, allowed: frozenset[str]) -> dict[str, Any]:
    value = data[name]
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] 必须是表")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"[{name}] 未知配置项：{', '.join(sorted(unknown))}")
    return dict(value)


def _apply_settings(config: AppConfig, data: Mapping[str, Any]) -> AppConfig:
    if not isinstance(data, dict):
        raise ValueError("配置文件顶层必须是表")

    unknown_top = set(data) - _SETTINGS_TOP_KEYS
    if unknown_top:
        raise ValueError(f"未知配置项：{', '.join(sorted(unknown_top))}")

    updates: dict[str, Any] = {}
    if "sample_rate" in data:
        updates["sample_rate"] = data["sample_rate"]
    if "keep_punctuation_default" in data:
        updates["keep_punctuation_default"] = _require_bool(
            "keep_punctuation_default", data["keep_punctuation_default"]
        )
    if "offline_inference" in data:
        updates["offline_inference"] = _require_bool(
            "offline_inference", data["offline_inference"]
        )
    if "cuda_runtime_dir" in data:
        value = data["cuda_runtime_dir"]
        if not isinstance(value, str):
            raise ValueError("cuda_runtime_dir 必须是字符串")
        updates["cuda_runtime_dir"] = value.strip()
    if "pause" in data:
        section = _read_section(data, "pause", _PAUSE_KEYS)
        updates["pause"] = replace(config.pause, **section)
    if "chunking" in data:
        section = _read_section(data, "chunking", _CHUNKING_KEYS)
        updates["chunking"] = replace(config.chunking, **section)
    if "vad" in data:
        section = _read_section(data, "vad", _VAD_KEYS)
        updates["vad"] = replace(config.vad, **section)
    if "layout" in data:
        section = _read_section(data, "layout", _LAYOUT_KEYS)
        updates["layout"] = replace(config.layout, **section)
    if "download" in data:
        section = _read_section(data, "download", _DOWNLOAD_KEYS)
        updates["download"] = replace(config.download, **section)

    return replace(config, **updates)


def load_app_config(
    settings_path: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load runtime settings from TOML, returning defaults when the file is absent.

    ``env`` is only used for path resolution in tests; the settings file itself
    cannot override ``paths``. Raises :class:`ConfigError` for unreadable or
    invalid configuration.
    """
    paths = AppPaths.for_user(env=env)
    config = AppConfig(paths=paths)
    path = Path(settings_path) if settings_path is not None else paths.settings_path

    if not path.exists():
        return config
    if not path.is_file():
        raise ConfigError(f"配置文件路径不是文件：{path}")

    try:
        text = path.read_text(encoding="utf-8")
        data = tomllib.loads(text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"无法读取配置文件 {path}：{exc}") from exc

    try:
        return _apply_settings(config, data)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"配置文件 {path} 无效：{exc}") from exc


__all__ = [
    "APP_NAME",
    "SAMPLE_RATE",
    "DOWNLOAD_SOURCES",
    "AppPaths",
    "PauseConfig",
    "ChunkingConfig",
    "VadConfig",
    "LayoutConfig",
    "DownloadConfig",
    "AppConfig",
    "load_app_config",
]
