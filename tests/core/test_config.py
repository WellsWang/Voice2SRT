from __future__ import annotations

from pathlib import Path

import pytest

from voice2srt.config import (
    APP_NAME,
    SAMPLE_RATE,
    AppConfig,
    AppPaths,
    ChunkingConfig,
    DownloadConfig,
    LayoutConfig,
    PauseConfig,
    VadConfig,
    load_app_config,
)
from voice2srt.core.errors import ConfigError

pytestmark = pytest.mark.unit


def test_app_paths_for_user(user_env):
    paths = AppPaths.for_user(env=user_env)
    tmp = Path(user_env["LOCALAPPDATA"]).parent
    assert paths.app_name == APP_NAME
    assert paths.config_dir == tmp / "roaming" / "Voice2SRT"
    assert paths.models_dir == tmp / "local" / "Voice2SRT" / "models"
    assert paths.logs_dir == tmp / "local" / "Voice2SRT" / "logs"
    assert paths.temp_dir == tmp / "local" / "Voice2SRT" / "temp"
    assert paths.settings_path == paths.config_dir / "settings.toml"
    assert paths.models_config_path == paths.config_dir / "models.toml"
    assert paths.last_good_models_path == paths.config_dir / "models.last_good.toml"


def test_app_paths_ensure_directories_is_idempotent(user_env):
    paths = AppPaths.for_user(env=user_env)
    paths.ensure_directories()
    for directory in (paths.config_dir, paths.models_dir, paths.logs_dir, paths.temp_dir):
        assert directory.is_dir()
    paths.ensure_directories()


def test_app_paths_ensure_directories_wraps_errors(user_env):
    paths = AppPaths.for_user(env=user_env)
    paths.config_dir.parent.mkdir(parents=True, exist_ok=True)
    paths.config_dir.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ConfigError):
        paths.ensure_directories()


def test_default_config_matches_design():
    cfg = load_app_config(env={"APPDATA": "R", "LOCALAPPDATA": "L", "USERPROFILE": "H"})
    assert cfg.sample_rate == SAMPLE_RATE == 16000
    assert cfg.pause == PauseConfig(sentence_s=0.65, clause_s=0.25, min_silence_ratio=0.50)
    assert cfg.chunking == ChunkingConfig(target_s=30.0, max_s=60.0)
    assert cfg.vad == VadConfig(
        threshold=0.5,
        smoothing_window_frames=5,
        min_speech_ms=250,
        min_silence_ms=100,
    )
    assert cfg.layout == LayoutConfig(
        max_cue_duration_s=6.0,
        max_lines=2,
        cjk_line_width=16,
        latin_line_width=42,
        cjk_cps_warn=9.0,
        latin_cps_warn=17.0,
    )
    assert cfg.download == DownloadConfig(
        source_order=("modelscope", "huggingface"),
        retries_per_source=3,
        reserve_mb=512,
    )
    assert cfg.keep_punctuation_default is True
    assert cfg.offline_inference is True
    assert cfg.paths.config_dir == Path("R") / "Voice2SRT"


def test_load_missing_settings_returns_defaults(tmp_path, user_env):
    missing = tmp_path / "does-not-exist.toml"
    cfg = load_app_config(missing, env=user_env)
    assert cfg.pause.sentence_s == 0.65
    assert cfg.paths.config_dir == Path(user_env["APPDATA"]) / "Voice2SRT"


def test_load_partial_settings_overrides_only_given_values(tmp_path, user_env):
    settings = tmp_path / "settings.toml"
    settings.write_text(
        "\n".join(
            [
                "keep_punctuation_default = false",
                "offline_inference = false",
                "[pause]",
                "sentence_s = 0.8",
                "clause_s = 0.3",
                "min_silence_ratio = 0.6",
                "[vad]",
                "threshold = 0.6",
                "smoothing_window_frames = 3",
                "min_speech_ms = 200",
                "min_silence_ms = 120",
                "[layout]",
                "max_lines = 1",
                "cjk_line_width = 14",
                "[download]",
                'source_order = ["huggingface", "modelscope"]',
                "retries_per_source = 1",
                "reserve_mb = 1024",
            ]
        ),
        encoding="utf-8",
    )
    cfg = load_app_config(settings, env=user_env)
    assert cfg.keep_punctuation_default is False
    assert cfg.offline_inference is False
    assert cfg.pause == PauseConfig(sentence_s=0.8, clause_s=0.3, min_silence_ratio=0.6)
    assert cfg.layout.max_lines == 1
    assert cfg.layout.cjk_line_width == 14
    assert cfg.layout.latin_line_width == 42  # untouched
    assert cfg.download.source_order == ("huggingface", "modelscope")
    assert cfg.download.retries_per_source == 1
    assert cfg.download.reserve_mb == 1024
    assert cfg.chunking == ChunkingConfig()
    assert cfg.vad == VadConfig(
        threshold=0.6,
        smoothing_window_frames=3,
        min_speech_ms=200,
        min_silence_ms=120,
    )


@pytest.mark.parametrize(
    "content",
    [
        "sample_rate = 48000",
        'keep_punctuation_default = "yes"',
        "unknown_key = 1",
        "[unknown]\nx = 1",
        "pause = 1",
        "[pause]\nsentence_s = 0.25\nclause_s = 0.30",
        "[pause]\nsentence_s = 0.6\nmin_silence_ratio = 1.2",
        "[pause]\nclause_s = 0",
        "[pause]\nsentence_s = 'fast'",
        "[pause]\nsentence_s = nan",
        "[layout]\nmax_cue_duration_s = inf",
        "[pause]\nunknown = 1",
        "[chunking]\ntarget_s = 0",
        "[chunking]\ntarget_s = 40\nmax_s = 30",
        "[chunking]\nmax_s = 301",
        "[vad]\nthreshold = 0",
        "[vad]\nthreshold = 1.0",
        "[vad]\nthreshold = 'high'",
        "[vad]\nsmoothing_window_frames = 0",
        "[vad]\nsmoothing_window_frames = 1.5",
        "[vad]\nmin_speech_ms = -1",
        "[vad]\nmin_silence_ms = -1",
        "[vad]\nunknown = 1",
        "vad = 1",
        "[layout]\nmax_lines = 0",
        "[layout]\nmax_cue_duration_s = -1",
        "[layout]\ncjk_line_width = 0",
        '[layout]\nlatin_line_width = "wide"',
        "[download]\nsource_order = []",
        '[download]\nsource_order = ["modelscope", "modelscope"]',
        '[download]\nsource_order = ["ftp"]',
        "[download]\nretries_per_source = -1",
        "[download]\nreserve_mb = -5",
        "[pause\nsentence_s = 0.65",
    ],
)
def test_invalid_settings_raise_config_error(tmp_path, user_env, content):
    settings = tmp_path / "bad.toml"
    settings.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_app_config(settings, env=user_env)


def test_settings_path_is_not_a_file(tmp_path, user_env):
    folder = tmp_path / "settings.toml"
    folder.mkdir()
    with pytest.raises(ConfigError):
        load_app_config(folder, env=user_env)


def test_direct_config_validation_and_tuple_normalization():
    with pytest.raises(ValueError):
        AppConfig(sample_rate=8000)
    with pytest.raises(ValueError):
        PauseConfig(sentence_s=0.2, clause_s=0.2)
    with pytest.raises(ValueError):
        ChunkingConfig(target_s=70, max_s=60)
    with pytest.raises(ValueError):
        LayoutConfig(cjk_line_width=0)
    with pytest.raises(ValueError):
        VadConfig(threshold=0.0)
    with pytest.raises(ValueError):
        VadConfig(threshold=1.0)
    with pytest.raises(ValueError):
        VadConfig(smoothing_window_frames=0)
    with pytest.raises(ValueError):
        VadConfig(min_speech_ms=-1)
    with pytest.raises(ValueError):
        VadConfig(min_silence_ms=-1)
    with pytest.raises(ValueError):
        VadConfig(threshold=True)  # type: ignore[arg-type]
    assert VadConfig(threshold=0.5, smoothing_window_frames=1, min_speech_ms=0, min_silence_ms=0)
    download = DownloadConfig(source_order=["huggingface"])
    assert download.source_order == ("huggingface",)
    with pytest.raises(ValueError):
        DownloadConfig(source_order="modelscope")  # type: ignore[arg-type]
