from __future__ import annotations

import hashlib

import pytest

from voice2srt.core.errors import ModelCatalogError
from voice2srt.models import catalog_loader
from voice2srt.models.catalog_loader import (
    CatalogStore,
    bundled_template_path,
    load_catalog_text,
    serialize_catalog,
)
from tests.models.helpers import DEFAULT_TEMPLATE_TEXT, make_paths, model_block

pytestmark = pytest.mark.unit

EXTRA_MODEL = model_block(
    "qwen3-asr-0.6b-alt",
    "Qwen3-ASR-0.6B Alt",
    ["qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b"],
    recommended=False,
    sort_order=5,
)


def make_store(tmp_path, *, template_path=None, registry=None):
    paths = make_paths(tmp_path)
    store = CatalogStore(
        paths.models_config_path,
        paths.last_good_models_path,
        template_path=template_path if template_path is not None else bundled_template_path(),
        registry=registry,
    )
    return paths, store


def test_first_load_seeds_user_config_and_last_good_from_template(tmp_path):
    paths, store = make_store(tmp_path)
    assert not paths.models_config_path.exists()

    state = store.load()

    assert state.reloaded is True
    assert state.config_error is None
    assert state.fallback_used is False
    assert state.last_good_error is None
    assert state.snapshot.origin == "user"
    assert state.snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")
    assert state.snapshot.errors == ()

    assert paths.models_config_path.read_bytes() == bundled_template_path().read_bytes()
    assert state.user_fingerprint == hashlib.sha256(paths.models_config_path.read_bytes()).hexdigest()
    assert state.snapshot.fingerprint == state.user_fingerprint

    # last_good is the normalized effective snapshot, parseable and warning-free.
    assert paths.last_good_models_path.is_file()
    last_good = load_catalog_text(paths.last_good_models_path.read_text(encoding="utf-8"), origin="last_good")
    assert last_good.enabled_ids == state.snapshot.enabled_ids
    assert last_good.errors == ()


def test_unchanged_file_is_not_reparsed_unless_forced(tmp_path, monkeypatch):
    paths, store = make_store(tmp_path)
    real_parse = catalog_loader.load_catalog_text
    calls: list[dict] = []

    def counting_parse(*args, **kwargs):
        calls.append(kwargs)
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(catalog_loader, "load_catalog_text", counting_parse)

    first = store.load()
    assert first.reloaded is True
    assert len(calls) == 1

    second = store.load()
    assert second.reloaded is False
    assert second.snapshot is first.snapshot
    assert len(calls) == 1

    forced = store.load(force=True)
    assert forced.reloaded is True
    assert len(calls) == 2
    assert forced.snapshot.enabled_ids == first.snapshot.enabled_ids


def test_hot_reload_reads_changed_file_updates_last_good(tmp_path):
    paths, store = make_store(tmp_path)
    store.load()

    paths.models_config_path.write_text(DEFAULT_TEMPLATE_TEXT + "\n" + EXTRA_MODEL, encoding="utf-8")
    state = store.load()
    assert state.reloaded is True
    assert state.config_error is None
    assert state.snapshot.enabled_ids == (
        "qwen3-asr-0.6b-alt",
        "qwen3-asr-1.7b",
        "qwen3-asr-0.6b",
    )
    assert "qwen3-asr-0.6b-alt" in paths.last_good_models_path.read_text(encoding="utf-8")

    # Remove the added model again.
    paths.models_config_path.write_text(DEFAULT_TEMPLATE_TEXT, encoding="utf-8")
    state2 = store.load()
    assert state2.reloaded is True
    assert state2.snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")
    assert "qwen3-asr-0.6b-alt" not in paths.last_good_models_path.read_text(encoding="utf-8")


def test_item_errors_are_reported_but_last_good_contains_only_valid_entries(tmp_path):
    paths, store = make_store(tmp_path)
    broken_model = model_block(
        "broken-model", "Broken", ["missing-component", "qwen3-forced-aligner-0.6b"]
    )
    user_text = DEFAULT_TEMPLATE_TEXT + "\n" + broken_model
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    paths.models_config_path.write_text(user_text, encoding="utf-8")

    state = store.load()
    assert state.config_error is None
    assert state.fallback_used is False
    assert [e.code for e in state.snapshot.errors] == ["missing_or_invalid_component"]
    assert state.snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")

    last_good_text = paths.last_good_models_path.read_text(encoding="utf-8")
    assert "broken-model" not in last_good_text
    last_good = load_catalog_text(last_good_text)
    assert last_good.errors == ()
    assert last_good.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")

    # A later fatal error on restart falls back to that clean last_good snapshot.
    bad_text = "schema_version = 1\nthis is not toml ["
    paths.models_config_path.write_text(bad_text, encoding="utf-8")
    fresh = CatalogStore(
        paths.models_config_path,
        paths.last_good_models_path,
        template_path=bundled_template_path(),
    )
    fallback = fresh.load()
    assert fallback.fallback_used is True
    assert fallback.config_error is not None
    assert fallback.snapshot.origin == "last_good"
    assert fallback.snapshot.errors == ()
    assert fallback.snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")
    assert paths.models_config_path.read_text(encoding="utf-8") == bad_text  # never overwritten


def test_fatal_error_keeps_previous_in_memory_snapshot_and_recovers_when_fixed(tmp_path):
    paths, store = make_store(tmp_path)
    first = store.load()
    user_text = DEFAULT_TEMPLATE_TEXT + "\n" + EXTRA_MODEL
    paths.models_config_path.write_text(user_text, encoding="utf-8")
    good = store.load()
    good_ids = good.snapshot.enabled_ids
    assert "qwen3-asr-0.6b-alt" in good_ids
    last_good_before = paths.last_good_models_path.read_text(encoding="utf-8")

    bad_text = "schema_version = 999\n"
    paths.models_config_path.write_text(bad_text, encoding="utf-8")
    fallback = store.load()
    assert fallback.reloaded is True
    assert fallback.fallback_used is True
    assert "schema_version" in (fallback.config_error or "")
    assert fallback.snapshot is good.snapshot  # previous in-memory snapshot retained
    assert fallback.snapshot.origin == "user"
    assert paths.last_good_models_path.read_text(encoding="utf-8") == last_good_before
    assert paths.models_config_path.read_text(encoding="utf-8") == bad_text

    # Repeated load with unchanged bad file uses cached fallback (not reparsed).
    again = store.load()
    assert again.reloaded is False
    assert again.fallback_used is True
    assert again.config_error == fallback.config_error

    # Fixing the file recovers, without force.
    fixed_text = DEFAULT_TEMPLATE_TEXT + "\n" + model_block(
        "fixed-model", "Fixed", ["qwen3-asr-1.7b", "qwen3-forced-aligner-0.6b"], sort_order=30
    )
    paths.models_config_path.write_text(fixed_text, encoding="utf-8")
    recovered = store.load()
    assert recovered.reloaded is True
    assert recovered.fallback_used is False
    assert recovered.config_error is None
    assert "fixed-model" in recovered.snapshot.enabled_ids
    assert "fixed-model" in paths.last_good_models_path.read_text(encoding="utf-8")


def test_startup_with_invalid_config_and_no_last_good_uses_bundled_template(tmp_path):
    paths, store = make_store(tmp_path)
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    bad_text = "[models\nid = 'broken'"
    paths.models_config_path.write_text(bad_text, encoding="utf-8")

    state = store.load()
    assert state.fallback_used is True
    assert state.config_error is not None
    assert state.snapshot.origin == "bundled_template"
    assert state.snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")
    assert paths.models_config_path.read_text(encoding="utf-8") == bad_text
    assert not paths.last_good_models_path.exists()  # fallback must not overwrite recovery copy

    again = store.load()
    assert again.reloaded is False
    assert again.snapshot is state.snapshot
    assert again.config_error == state.config_error


def test_corrupt_last_good_is_ignored_and_not_overwritten(tmp_path):
    paths, store = make_store(tmp_path)
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    paths.models_config_path.write_text("schema_version = 2", encoding="utf-8")
    paths.last_good_models_path.write_text("garbage last good [", encoding="utf-8")

    state = store.load()
    assert state.snapshot.origin == "bundled_template"
    assert state.fallback_used is True
    assert paths.last_good_models_path.read_text(encoding="utf-8") == "garbage last good ["

    paths.models_config_path.write_text(DEFAULT_TEMPLATE_TEXT, encoding="utf-8")
    recovered = store.load()
    assert recovered.snapshot.origin == "user"
    assert recovered.fallback_used is False
    assert load_catalog_text(paths.last_good_models_path.read_text(encoding="utf-8")).errors == ()


def test_last_good_write_failure_is_reported_but_load_succeeds(tmp_path):
    paths, store = make_store(tmp_path)
    paths.last_good_models_path.mkdir(parents=True, exist_ok=True)  # directory blocks file replace

    state = store.load()
    assert state.config_error is None
    assert state.fallback_used is False
    assert state.snapshot.origin == "user"
    assert state.last_good_error is not None
    assert "无法写入" in state.last_good_error
    assert not (paths.last_good_models_path.parent / f".{paths.last_good_models_path.name}.tmp").exists()


def test_missing_template_with_missing_user_config_raises(tmp_path):
    paths, store = make_store(tmp_path, template_path=tmp_path / "missing-template.toml")
    with pytest.raises(ModelCatalogError):
        store.load()
    assert not paths.models_config_path.exists()


def test_missing_user_config_is_reseeded_without_overwriting_existing(tmp_path):
    paths, store = make_store(tmp_path)
    store.load()
    default_bytes = paths.models_config_path.read_bytes()

    modified = DEFAULT_TEMPLATE_TEXT + "\n" + EXTRA_MODEL
    paths.models_config_path.write_text(modified, encoding="utf-8")
    store.load()
    assert paths.models_config_path.read_text(encoding="utf-8") == modified

    # Deleting the user file reseeds it from the template (previous edits are gone by design).
    paths.models_config_path.unlink()
    reseeded = store.load()
    assert paths.models_config_path.is_file()
    assert paths.models_config_path.read_bytes() == default_bytes
    assert reseeded.reloaded is True
    assert reseeded.snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")


def test_serialize_catalog_last_good_roundtrip_via_store(tmp_path):
    paths, store = make_store(tmp_path)
    store.load()
    serialized = serialize_catalog(store.current_state.snapshot)  # type: ignore[union-attr]
    assert paths.last_good_models_path.read_text(encoding="utf-8") == serialized
