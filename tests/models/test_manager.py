from __future__ import annotations

import json
import threading

import pytest

from voice2srt.core.errors import (
    DownloadCancelled,
    ModelDownloadError,
    ModelNotFoundError,
)
from voice2srt.models.fakes import FakeInstaller, write_fake_component
from voice2srt.models.manager import (
    EMPTY_CATALOG_MESSAGE,
    ModelManager,
)
from tests.models.helpers import DEFAULT_TEMPLATE_TEXT, make_paths, model_block

pytestmark = pytest.mark.unit


def setup_manager(tmp_path, *, template_text: str | None = None, installer=None):
    paths = make_paths(tmp_path)
    if template_text is not None:
        paths.config_dir.mkdir(parents=True, exist_ok=True)
        paths.models_config_path.write_text(template_text, encoding="utf-8")
    fake = installer if installer is not None else FakeInstaller(models_root=paths.models_dir)
    manager = ModelManager(paths, installer=fake)
    return paths, manager, fake


def make_local(manager: ModelManager, component_id: str):
    component = manager.snapshot.components[component_id]
    return write_fake_component(manager.models_root, component)


def ids(items) -> list[str]:
    return [item.id for item in items]


def write_config(paths, text: str) -> None:
    paths.models_config_path.write_text(text, encoding="utf-8")


def disable_model_block(text: str, model_id: str) -> str:
    """Replace only the model block's ``enabled = true`` with false."""
    marker = f'[[models]]\nid = "{model_id}"\n'
    start = text.index(marker)
    next_block = text.find("[[models]]", start + len(marker))
    end = len(text) if next_block == -1 else next_block
    block = text[start:end]
    assert "enabled = true" in block
    text = text[:start] + block.replace("enabled = true", "enabled = false", 1) + text[end:]
    return text


# ---------------------------------------------------------------------------
# Initial state, labels, shared aligner
# ---------------------------------------------------------------------------


def test_initial_catalog_seeds_user_config_and_selects_recommended_model(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    assert paths.models_config_path.is_file()
    assert paths.last_good_models_path.is_file()
    assert manager.catalog_state.config_error is None
    assert ids(manager.options) == ["qwen3-asr-1.7b", "qwen3-asr-0.6b"]
    assert [o.label for o in manager.options] == ["Qwen3-ASR-1.7B", "Qwen3-ASR-0.6B"]
    assert all(o.is_local is False for o in manager.options)
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert manager.last_reload is not None
    assert manager.last_reload.selection_changed is True
    assert manager.last_reload.selection_message is None


def test_local_label_requires_complete_manifest_and_all_files(tmp_path):
    _paths, manager, _fake = setup_manager(tmp_path)
    make_local(manager, "qwen3-asr-1.7b")
    make_local(manager, "qwen3-forced-aligner-0.6b")
    manager.refresh_local()

    assert manager.model_label("qwen3-asr-1.7b") == "Qwen3-ASR-1.7B（本地）"
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B"
    assert manager.is_model_local("qwen3-asr-1.7b") is True
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert [o.label for o in manager.options] == ["Qwen3-ASR-1.7B（本地）", "Qwen3-ASR-0.6B"]
    assert [o.is_local for o in manager.options] == [True, False]


def test_shared_aligner_is_not_included_when_already_local(tmp_path):
    _paths, manager, fake = setup_manager(tmp_path)
    make_local(manager, "qwen3-forced-aligner-0.6b")
    manager.refresh_local()

    assert manager.is_model_local("qwen3-asr-1.7b") is False
    assert [c.id for c in manager.missing_components("qwen3-asr-1.7b")] == ["qwen3-asr-1.7b"]
    assert [c.id for c in manager.missing_components("qwen3-asr-0.6b")] == ["qwen3-asr-0.6b"]

    result = manager.download_model("qwen3-asr-0.6b")
    assert result.already_local is False
    assert [c.component_id for c in result.installed] == ["qwen3-asr-0.6b"]
    assert [[c.id for c in call] for call in fake.calls] == [["qwen3-asr-0.6b"]]
    assert manager.is_model_local("qwen3-asr-0.6b") is True
    assert manager.is_model_local("qwen3-asr-1.7b") is False
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B（本地）"


def test_download_only_missing_components_and_skip_when_already_local(tmp_path):
    _paths, manager, fake = setup_manager(tmp_path)
    events = []
    result = manager.download_model("qwen3-asr-0.6b", progress_callback=events.append)

    assert result.model_id == "qwen3-asr-0.6b"
    assert result.already_local is False
    assert [c.component_id for c in result.installed] == [
        "qwen3-asr-0.6b",
        "qwen3-forced-aligner-0.6b",
    ]
    assert [[c.id for c in call] for call in fake.calls] == [
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"]
    ]
    assert events and events[-1].overall_percent == pytest.approx(100.0)
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B（本地）"
    assert manager.model_label("qwen3-asr-1.7b") == "Qwen3-ASR-1.7B"
    manifest = manager.component_status("qwen3-asr-0.6b").manifest
    assert manifest is not None and manifest.source == "fake"

    # Calling again downloads nothing and emits no further installer events.
    event_count = len(events)
    again = manager.download_model("qwen3-asr-0.6b")
    assert again.already_local is True
    assert again.installed == ()
    assert len(fake.calls) == 1
    assert len(events) == event_count

    # 1.7B only needs its ASR component now that the aligner is local.
    result2 = manager.download_model("qwen3-asr-1.7b")
    assert [c.component_id for c in result2.installed] == ["qwen3-asr-1.7b"]
    assert [[c.id for c in call] for call in fake.calls][-1] == ["qwen3-asr-1.7b"]
    assert manager.is_model_local("qwen3-asr-1.7b") is True
    assert manager.is_model_local("qwen3-asr-0.6b") is True


# ---------------------------------------------------------------------------
# Local detection details
# ---------------------------------------------------------------------------


def test_partial_corrupt_or_mismatched_component_is_not_local(tmp_path):
    _paths, manager, _fake = setup_manager(tmp_path)
    make_local(manager, "qwen3-forced-aligner-0.6b")
    comp_dir = make_local(manager, "qwen3-asr-0.6b")
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is True

    # Missing data file.
    (comp_dir / "weights.bin").unlink()
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert "缺少文件" in (manager.component_status("qwen3-asr-0.6b").reason or "")
    assert [c.id for c in manager.missing_components("qwen3-asr-0.6b")] == ["qwen3-asr-0.6b"]

    # Wrong file size.
    make_local(manager, "qwen3-asr-0.6b")
    (comp_dir / "weights.bin").write_bytes(b"x")
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert "大小不符" in (manager.component_status("qwen3-asr-0.6b").reason or "")

    # Corrupt manifest JSON.
    make_local(manager, "qwen3-asr-0.6b")
    (comp_dir / "complete.json").write_text("{broken", encoding="utf-8")
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert "完成标记无效" in (manager.component_status("qwen3-asr-0.6b").reason or "")

    # Manifest version / component_id mismatch.
    make_local(manager, "qwen3-asr-0.6b")
    manifest_path = comp_dir / "complete.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["version"] = "some-other-version"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert "版本与当前配置不匹配" in (manager.component_status("qwen3-asr-0.6b").reason or "")

    # Missing complete.json.
    make_local(manager, "qwen3-asr-0.6b", )
    (comp_dir / "complete.json").unlink()
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert "complete.json" in (manager.component_status("qwen3-asr-0.6b").reason or "")


def test_revision_only_change_keeps_local_but_warns_version_should_change(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    make_local(manager, "qwen3-forced-aligner-0.6b")
    make_local(manager, "qwen3-asr-0.6b")
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is True

    old_rev = manager.snapshot.components["qwen3-asr-0.6b"].modelscope.revision  # type: ignore[union-attr]
    new_rev = "1" * 40
    assert old_rev != new_rev
    text = DEFAULT_TEMPLATE_TEXT.replace(old_rev, new_rev, 1)
    write_config(paths, text)
    result = manager.reload()
    assert result.reloaded is True
    assert manager.snapshot.components["qwen3-asr-0.6b"].modelscope.revision == new_rev  # type: ignore[union-attr]
    assert manager.is_model_local("qwen3-asr-0.6b") is True  # still keyed by version
    stale = [w for w in manager.local_warnings if w.code == "stale_local_version"]
    assert len(stale) == 1 and stale[0].component_id == "qwen3-asr-0.6b"
    assert any(w.code == "stale_local_version" for w in result.warnings)

    # Bumping version makes the new version absent until downloaded.
    old_snippet = (
        '[components."qwen3-asr-0.6b"]\n'
        'kind = "asr"\n'
        'adapter = "qwen3_asr"\n'
        'version = "2026-12-22-m0"'
    )
    new_snippet = old_snippet.replace('version = "2026-12-22-m0"', 'version = "v2"')
    assert old_snippet in text
    write_config(paths, text.replace(old_snippet, new_snippet, 1))
    result2 = manager.reload()
    assert result2.reloaded is True
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert [c.id for c in manager.missing_components("qwen3-asr-0.6b")] == ["qwen3-asr-0.6b"]
    assert manager.is_model_local("qwen3-asr-1.7b") is False  # 1.7B ASR is still absent
    assert manager.component_status("qwen3-forced-aligner-0.6b").ready is True
    assert not [w for w in manager.local_warnings if w.component_id == "qwen3-asr-0.6b"]


def test_external_file_deletion_updates_labels_on_reload_even_without_config_change(tmp_path):
    _paths, manager, _fake = setup_manager(tmp_path)
    aligner_dir = make_local(manager, "qwen3-forced-aligner-0.6b")
    asr_dir = make_local(manager, "qwen3-asr-0.6b")
    manager.refresh_local()
    assert manager.is_model_local("qwen3-asr-0.6b") is True
    assert (asr_dir / "weights.bin").is_file() and (aligner_dir / "weights.bin").is_file()

    (asr_dir / "weights.bin").unlink()
    result = manager.reload()
    assert result.reloaded is False  # catalog text did not change
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B"


# ---------------------------------------------------------------------------
# Config-driven updates and selection reconciliation
# ---------------------------------------------------------------------------


def test_config_only_add_model_changes_dropdown_without_code(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    added = model_block(
        "qwen3-asr-0.6b-alt",
        "Qwen3-ASR-0.6B Alt",
        ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
        recommended=False,
        sort_order=5,
    )
    write_config(paths, DEFAULT_TEMPLATE_TEXT + "\n" + added)
    result = manager.reload()
    assert result.reloaded is True
    assert result.selection_changed is False
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert ids(manager.options) == [
        "qwen3-asr-0.6b-alt",
        "qwen3-asr-1.7b",
        "qwen3-asr-0.6b",
    ]
    assert manager.model_label("qwen3-asr-0.6b-alt") == "Qwen3-ASR-0.6B Alt"
    assert manager.get_model("qwen3-asr-0.6b-alt").display_name == "Qwen3-ASR-0.6B Alt"


def test_rename_and_sort_keep_selection_by_model_id(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    manager.select_model("qwen3-asr-0.6b")
    renamed = DEFAULT_TEMPLATE_TEXT.replace(
        'display_name = "Qwen3-ASR-0.6B"', 'display_name = "Qwen3-ASR-0.6B 轻量"', 1
    ).replace("sort_order = 20", "sort_order = 5", 1)
    write_config(paths, renamed)
    result = manager.reload()
    assert result.reloaded is True
    assert result.selection_changed is False
    assert result.selection_message is None
    assert manager.selected_model_id == "qwen3-asr-0.6b"
    assert ids(manager.options) == ["qwen3-asr-0.6b", "qwen3-asr-1.7b"]
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B 轻量"


def test_disabling_selected_model_switches_to_recommended_and_explains(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    manager.select_model("qwen3-asr-0.6b")
    write_config(paths, disable_model_block(DEFAULT_TEMPLATE_TEXT, "qwen3-asr-0.6b"))
    result = manager.reload()
    assert result.selection_changed is True
    assert result.previous_model_id == "qwen3-asr-0.6b"
    assert result.selected_model_id == "qwen3-asr-1.7b"
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert result.selection_message == "原选择已不在模型清单中，已切换为 qwen3-asr-1.7b"
    assert ids(manager.options) == ["qwen3-asr-1.7b"]


def test_deleting_selected_model_without_recommended_switches_to_first_enabled(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    manager.select_model("qwen3-asr-0.6b")
    # Remove the 0.6B model block entirely and make the remaining model non-recommended.
    parts = DEFAULT_TEMPLATE_TEXT.split("[[models]]")  # [components/header, 1.7B block, 0.6B block]
    header, block_17, _block_06 = parts[0], parts[1], parts[2]
    text = header + "[[models]]" + block_17.replace("recommended = true", "recommended = false")
    write_config(paths, text)
    result = manager.reload()
    assert result.selection_changed is True
    assert result.previous_model_id == "qwen3-asr-0.6b"
    assert result.selected_model_id == "qwen3-asr-1.7b"
    assert "原选择已不在模型清单中" in (result.selection_message or "")


def test_empty_enabled_models_clears_selection_and_recovers(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    components_only = DEFAULT_TEMPLATE_TEXT.split("[[models]]")[0]
    write_config(paths, components_only)
    result = manager.reload()
    assert result.selection_changed is True
    assert manager.selected_model_id is None
    assert manager.options == ()
    assert result.selection_message == EMPTY_CATALOG_MESSAGE

    with pytest.raises(ModelNotFoundError):
        manager.select_model("qwen3-asr-1.7b")
    with pytest.raises(ModelNotFoundError):
        manager.download_model("qwen3-asr-1.7b")
    with pytest.raises(ModelNotFoundError):
        manager.is_model_local("qwen3-asr-1.7b")

    # All disabled is also a valid empty dropdown.
    all_disabled = components_only + "\n" + model_block(
        "only-disabled", "Disabled", ["qwen3-asr-1.7b", "qwen3-forced-aligner-0.6b"], enabled=False
    )
    write_config(paths, all_disabled)
    result2 = manager.reload()
    assert result2.selection_changed is False
    assert manager.selected_model_id is None
    assert manager.options == ()
    assert result2.selection_message == EMPTY_CATALOG_MESSAGE

    write_config(paths, DEFAULT_TEMPLATE_TEXT)
    recovered = manager.reload()
    assert recovered.selection_changed is True
    assert recovered.selection_message is None
    assert manager.selected_model_id == "qwen3-asr-1.7b"
    assert ids(manager.options) == ["qwen3-asr-1.7b", "qwen3-asr-0.6b"]


def test_select_model_unknown_or_disabled_raises(tmp_path):
    paths, manager, _fake = setup_manager(tmp_path)
    with pytest.raises(ModelNotFoundError):
        manager.select_model("does-not-exist")
    write_config(paths, disable_model_block(DEFAULT_TEMPLATE_TEXT, "qwen3-asr-0.6b"))
    manager.reload()
    with pytest.raises(ModelNotFoundError):
        manager.select_model("qwen3-asr-0.6b")
    with pytest.raises(KeyError):
        manager.component_status("unknown-component")


# ---------------------------------------------------------------------------
# Errors, fallback, downloads failure/cancel
# ---------------------------------------------------------------------------


def test_item_error_and_fatal_fallback_reported_without_losing_selection(tmp_path):
    paths, manager, fake = setup_manager(tmp_path)
    manager.select_model("qwen3-asr-0.6b")

    # Item-level error: valid models still load and selection stays.
    broken = model_block("broken", "Broken", ["missing-component", "qwen3-forced-aligner-0.6b"])
    write_config(paths, DEFAULT_TEMPLATE_TEXT + "\n" + broken)
    item = manager.reload()
    assert item.config_error is None
    assert item.fallback_used is False
    assert [e.code for e in item.errors] == ["missing_or_invalid_component"]
    assert manager.selected_model_id == "qwen3-asr-0.6b"
    assert ids(manager.options) == ["qwen3-asr-1.7b", "qwen3-asr-0.6b"]
    assert "broken" not in paths.last_good_models_path.read_text(encoding="utf-8")

    # Fatal error: previous snapshot kept in memory, selection unchanged.
    write_config(paths, "schema_version = 1\nthis is not toml [")
    fatal = manager.reload()
    assert fatal.fallback_used is True
    assert fatal.config_error is not None
    assert fatal.reloaded is True
    assert fatal.selection_changed is False
    assert manager.selected_model_id == "qwen3-asr-0.6b"
    assert ids(manager.options) == ["qwen3-asr-1.7b", "qwen3-asr-0.6b"]

    # "Restart" with the still-broken user config uses last_good on disk.
    restarted_fake = FakeInstaller(models_root=paths.models_dir)
    restarted = ModelManager(paths, installer=restarted_fake)
    assert restarted.catalog_state.fallback_used is True
    assert restarted.catalog_state.config_error is not None
    assert restarted.snapshot.origin == "last_good"
    assert restarted.selected_model_id == "qwen3-asr-1.7b"
    assert ids(restarted.options) == ["qwen3-asr-1.7b", "qwen3-asr-0.6b"]


def test_download_failure_leaves_model_not_local_and_can_retry(tmp_path):
    _paths, manager, fake = setup_manager(tmp_path)
    fake.fail_components = {"qwen3-asr-0.6b"}
    with pytest.raises(ModelDownloadError):
        manager.download_model("qwen3-asr-0.6b")
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B"
    assert not manager.models_root.joinpath("qwen3-asr-0.6b").exists()
    assert not manager.models_root.joinpath("qwen3-forced-aligner-0.6b").exists()
    staging = manager.models_root / ".staging"
    assert not staging.exists() or list(staging.rglob("*")) == []

    fake.fail_components = set()
    result = manager.download_model("qwen3-asr-0.6b")
    assert [c.component_id for c in result.installed] == [
        "qwen3-asr-0.6b",
        "qwen3-forced-aligner-0.6b",
    ]
    assert manager.is_model_local("qwen3-asr-0.6b") is True


def test_download_cancel_leaves_model_not_local(tmp_path):
    _paths, manager, fake = setup_manager(tmp_path)
    cancel_event = threading.Event()
    events = []

    def on_progress(event):
        events.append(event)
        cancel_event.set()  # set on the first event; install must stop before commit

    with pytest.raises(DownloadCancelled):
        manager.download_model("qwen3-asr-0.6b", cancel_event=cancel_event, progress_callback=on_progress)
    assert events
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert not manager.models_root.joinpath("qwen3-asr-0.6b").exists()
    assert not manager.models_root.joinpath("qwen3-forced-aligner-0.6b").exists()


def test_installer_reporting_success_without_files_is_rejected(tmp_path):
    paths = make_paths(tmp_path)
    fake = FakeInstaller(models_root=paths.models_dir, create_files=False)
    manager = ModelManager(paths, installer=fake)
    with pytest.raises(ModelDownloadError, match="仍不完整"):
        manager.download_model("qwen3-asr-0.6b")
    assert manager.is_model_local("qwen3-asr-0.6b") is False
    assert manager.model_label("qwen3-asr-0.6b") == "Qwen3-ASR-0.6B"
