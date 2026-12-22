from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from voice2srt.core.errors import ModelCatalogError
from voice2srt.core.models import ComponentKind
from voice2srt.models.adapters import (
    AdapterInfo,
    AdapterRegistry,
    builtin_adapter_registry,
)
from voice2srt.models.catalog_loader import (
    IssueLevel,
    bundled_template_path,
    load_catalog_text,
    serialize_catalog,
)
from tests.models.helpers import (
    BASE_COMPONENTS,
    DEFAULT_TEMPLATE_TEXT,
    NATIVE_ASR_COMPONENT,
    make_catalog,
    model_block,
    registry_with_fake_adapters,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Default template
# ---------------------------------------------------------------------------


def test_bundled_template_loads_without_issues_and_uses_m0_revisions():
    snapshot = load_catalog_text(DEFAULT_TEMPLATE_TEXT, registry=builtin_adapter_registry())
    assert snapshot.schema_version == 1
    assert snapshot.errors == ()
    assert snapshot.warnings == ()
    assert snapshot.enabled_ids == ("qwen3-asr-1.7b", "qwen3-asr-0.6b")
    assert snapshot.default_model_id == "qwen3-asr-1.7b"
    assert list(snapshot.components) == [
        "qwen3-asr-1.7b",
        "qwen3-asr-0.6b",
        "qwen3-forced-aligner-0.6b",
    ]

    asr = snapshot.get_component("qwen3-asr-1.7b")
    assert asr is not None
    assert asr.kind is ComponentKind.ASR
    assert asr.adapter == "qwen3_asr"
    assert asr.version == "2026-12-22-m0"
    assert asr.modelscope is not None and asr.huggingface is not None
    assert asr.modelscope.revision == "a04930dbe5419bfee073f7cade734f572689a3a8"
    assert asr.huggingface.revision == "7278e1e70fe206f11671096ffdd38061171dd6e5"

    model = snapshot.get_enabled_model("qwen3-asr-0.6b")
    assert model is not None
    assert model.display_name == "Qwen3-ASR-0.6B"
    assert model.components == ("qwen3-asr-0.6b", "qwen3-forced-aligner-0.6b")
    assert model.recommended is False


def test_bundled_template_file_exists_and_is_registered_path():
    path = bundled_template_path()
    assert path.is_file()
    assert path.name == "models.default.toml"


def test_snapshot_is_immutable():
    snapshot = load_catalog_text(DEFAULT_TEMPLATE_TEXT)
    with pytest.raises(FrozenInstanceError):
        snapshot.default_model_id = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        snapshot.components["x"] = None  # type: ignore[index]


# ---------------------------------------------------------------------------
# Ordering / defaults / empty catalogs
# ---------------------------------------------------------------------------


def test_sort_order_stable_ties_recommended_and_disabled_models():
    models = "".join(
        [
            model_block("m-b", "B", ["asr-a", "aligner-a"], recommended=False, sort_order=20),
            model_block("m-a", "A", ["asr-a", "aligner-a"], recommended=False, sort_order=10),
            model_block("m-c", "C", ["asr-a", "aligner-a"], recommended=True, sort_order=10),
            model_block(
                "m-disabled",
                "Disabled",
                ["asr-a", "aligner-a"],
                enabled=False,
                recommended=True,
                sort_order=1,
            ),
        ]
    )
    snapshot = load_catalog_text(make_catalog(models))
    assert not snapshot.errors
    assert snapshot.enabled_ids == ("m-a", "m-c", "m-b")  # stable tie: m-a before m-c
    assert snapshot.default_model_id == "m-c"  # recommended wins over sort order
    assert snapshot.get_enabled_model("m-disabled") is None
    assert snapshot.get_model("m-disabled") is not None


def test_no_recommended_selects_first_sorted_enabled():
    models = "".join(
        [
            model_block("m1", "M1", ["asr-a", "aligner-a"], recommended=False, sort_order=50),
            model_block("m2", "M2", ["asr-a", "aligner-a"], recommended=False, sort_order=5),
        ]
    )
    snapshot = load_catalog_text(make_catalog(models))
    assert snapshot.enabled_ids == ("m2", "m1")
    assert snapshot.default_model_id == "m2"


def test_empty_catalogs_are_valid():
    no_models = load_catalog_text("schema_version = 1\n")
    assert no_models.components == {}
    assert no_models.enabled_models == ()
    assert no_models.default_model_id is None
    assert no_models.errors == ()

    all_disabled = load_catalog_text(
        make_catalog(model_block("m1", "M1", ["asr-a", "aligner-a"], enabled=False))
    )
    assert all_disabled.enabled_models == ()
    assert all_disabled.default_model_id is None
    assert all_disabled.errors == ()


def test_enabled_flag_defaults_true_recommended_defaults_false_sort_defaults_100():
    models = model_block(
        "m-defaults", "Defaults", ["asr-a", "aligner-a"], enabled=None, recommended=None, sort_order=None
    )
    snapshot = load_catalog_text(make_catalog(models))
    model = snapshot.get_enabled_model("m-defaults")
    assert model is not None
    assert model.enabled is True
    assert model.recommended is False
    assert model.sort_order == 100


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_multiple_recommended_warning_picks_first_by_sort_order():
    models = "".join(
        [
            model_block("second-by-sort", "B", ["asr-a", "aligner-a"], recommended=True, sort_order=20),
            model_block("first-by-sort", "A", ["asr-a", "aligner-a"], recommended=True, sort_order=10),
        ]
    )
    snapshot = load_catalog_text(make_catalog(models))
    assert snapshot.default_model_id == "first-by-sort"
    warnings = [w for w in snapshot.warnings if w.code == "multiple_recommended"]
    assert len(warnings) == 1
    assert warnings[0].level is IssueLevel.WARNING
    assert "first-by-sort" in warnings[0].message and "second-by-sort" in warnings[0].message


def test_duplicate_display_name_warning_only_for_enabled_models():
    models = "".join(
        [
            model_block("m1", "Same", ["asr-a", "aligner-a"], sort_order=1),
            model_block("m2", "Same", ["asr-a", "aligner-a"], sort_order=2),
            model_block("m3", "Same", ["asr-a", "aligner-a"], enabled=False, sort_order=3),
        ]
    )
    snapshot = load_catalog_text(make_catalog(models))
    warnings = [w for w in snapshot.warnings if w.code == "duplicate_display_name"]
    assert len(warnings) == 1
    assert "m1" in warnings[0].message and "m2" in warnings[0].message
    assert "m3" not in warnings[0].message


def test_floating_revision_warns_for_each_source_and_keeps_loading():
    components = """
[components."asr-floating"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/asr"
revision_modelscope = "main"
repo_huggingface = "org/asr"
revision_huggingface = "Latest"

[components."aligner-a"]
kind = "aligner"
adapter = "qwen3_forced_aligner"
version = "v1"
repo_modelscope = "org/aligner"
revision_modelscope = "v1.0.0"
"""
    models = model_block("m1", "M1", ["asr-floating", "aligner-a"])
    snapshot = load_catalog_text(make_catalog(models, components=components))
    assert not snapshot.errors
    assert snapshot.enabled_ids == ("m1",)
    floating = [w for w in snapshot.warnings if w.code == "floating_revision"]
    assert len(floating) == 2
    assert {w.location for w in floating} == {
        "components.asr-floating.revision_modelscope",
        "components.asr-floating.revision_huggingface",
    }
    assert all(w.level is IssueLevel.WARNING for w in floating)


# ---------------------------------------------------------------------------
# Item-level errors (only offending entries are excluded)
# ---------------------------------------------------------------------------


def test_unknown_adapter_excludes_component_and_dependent_model_only():
    components = """
[components."asr-bad"]
kind = "asr"
adapter = "not_registered"
version = "v1"
repo_modelscope = "org/bad"
revision_modelscope = "rev-bad"

[components."asr-good"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/good"
revision_modelscope = "rev-good"

[components."aligner-a"]
kind = "aligner"
adapter = "qwen3_forced_aligner"
version = "v1"
repo_modelscope = "org/aligner"
revision_modelscope = "rev-aligner"
"""
    models = model_block("m-bad", "Bad", ["asr-bad", "aligner-a"], sort_order=1) + model_block(
        "m-good", "Good", ["asr-good", "aligner-a"], recommended=True, sort_order=2
    )
    snapshot = load_catalog_text(make_catalog(models, components=components))
    assert list(snapshot.components) == ["asr-good", "aligner-a"]
    assert snapshot.enabled_ids == ("m-good",)
    codes = [e.code for e in snapshot.errors]
    assert "unknown_adapter" in codes
    assert codes.count("missing_or_invalid_component") == 1
    bad_model_errors = [e for e in snapshot.errors if e.model_id == "m-bad"]
    assert bad_model_errors
    unknown = next(e for e in snapshot.errors if e.code == "unknown_adapter")
    assert unknown.component_id == "asr-bad"
    assert unknown.location == "components.asr-bad.adapter"


def test_component_source_pair_version_kind_and_key_validation():
    components = """
[components."only-repo"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/x"

[components."only-revision"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
revision_huggingface = "rev"

[components."no-source"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"

[components."bad-version"]
kind = "asr"
adapter = "qwen3_asr"
version = "bad version"
repo_modelscope = "org/x"
revision_modelscope = "rev"

[components."bad-kind"]
kind = "vad"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/x"
revision_modelscope = "rev"

[components."kind-mismatch"]
kind = "aligner"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/x"
revision_modelscope = "rev"

[components."extra-key"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/x"
revision_modelscope = "rev"
surprise = 1

[components."bad id"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/x"
revision_modelscope = "rev"

[components.".."]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/x"
revision_modelscope = "rev"
"""
    snapshot = load_catalog_text(make_catalog("", components=components))
    assert snapshot.components == {}
    codes = [e.code for e in snapshot.errors]
    assert codes.count("incomplete_source_pair") == 2
    assert codes.count("missing_source") == 1
    assert codes.count("invalid_version") == 1
    assert codes.count("invalid_kind") == 1
    assert codes.count("adapter_kind_mismatch") == 1
    assert codes.count("unknown_component_key") == 1
    assert codes.count("invalid_component_id") == 2
    # No invalid component is silently accepted.
    assert snapshot.enabled_models == ()


def test_model_field_validation_and_duplicate_ids():
    models = "".join(
        [
            model_block("m1", "M1", ["asr-a", "aligner-a"], sort_order=10),
            # duplicate id: skipped before parsing, even though otherwise valid
            model_block("m1", "M1 duplicate", ["asr-a", "aligner-a"], sort_order=20),
            # missing id
            '[[models]]\ndisplay_name = "No Id"\ncomponents = ["asr-a", "aligner-a"]\n',
            # missing display name
            '[[models]]\nid = "no-display"\ncomponents = ["asr-a", "aligner-a"]\n',
            # invalid field types
            '[[models]]\nid = "bad-enabled"\ndisplay_name = "X"\ncomponents = ["asr-a", "aligner-a"]\nenabled = "yes"\n',
            '[[models]]\nid = "bad-recommended"\ndisplay_name = "X"\ncomponents = ["asr-a", "aligner-a"]\nrecommended = 1\n',
            '[[models]]\nid = "bad-sort"\ndisplay_name = "X"\ncomponents = ["asr-a", "aligner-a"]\nsort_order = "1"\n',
            # unknown key
            model_block("extra", "Extra", ["asr-a", "aligner-a"], extra_fields="surprise = true"),
            # empty components
            '[[models]]\nid = "empty"\ndisplay_name = "Empty"\ncomponents = []\n',
            # missing component
            model_block("missing-comp", "Missing", ["does-not-exist", "aligner-a"]),
            # duplicate component ref
            model_block("dup-comp", "Dup", ["asr-a", "asr-a", "aligner-a"]),
            # zero ASR
            model_block("zero-asr", "Zero", ["aligner-a"]),
            # two ASR
            model_block("two-asr", "Two", ["asr-a", "asr-b", "aligner-a"]),
            # aligner required but missing
            model_block("no-aligner", "NoAligner", ["asr-a"]),
        ]
    )
    snapshot = load_catalog_text(make_catalog(models))
    assert snapshot.enabled_ids == ("m1",)
    assert snapshot.get_model("m1") is not None
    assert snapshot.get_model("m1").display_name == "M1"

    codes = [e.code for e in snapshot.errors]
    assert codes.count("duplicate_model_id") == 1
    assert codes.count("missing_model_id") == 1
    assert codes.count("missing_display_name") == 1
    assert codes.count("invalid_enabled") == 1
    assert codes.count("invalid_recommended") == 1
    assert codes.count("invalid_sort_order") == 1
    assert codes.count("unknown_model_key") == 1
    assert codes.count("empty_components") == 1
    assert codes.count("missing_or_invalid_component") == 1
    assert codes.count("duplicate_component_ref") == 1
    assert codes.count("asr_count") == 2
    assert codes.count("aligner_count") == 1


def test_native_timestamp_adapter_allows_zero_or_one_aligner_but_not_two():
    components = BASE_COMPONENTS + NATIVE_ASR_COMPONENT + """
[components."aligner-b"]
kind = "aligner"
adapter = "fake_aligner"
version = "v1"
repo_modelscope = "org/aligner-b"
revision_modelscope = "rev-aligner-b"
"""
    models = "".join(
        [
            model_block("native-zero", "Native zero", ["native-asr"], sort_order=1),
            model_block("native-one", "Native one", ["native-asr", "aligner-a"], sort_order=2),
            model_block("native-two", "Native two", ["native-asr", "aligner-a", "aligner-b"], sort_order=3),
            model_block("qwen-zero", "Qwen zero", ["asr-a"], sort_order=4),
            model_block(
                "qwen-two", "Qwen two", ["asr-a", "aligner-a", "aligner-b"], sort_order=5
            ),
        ]
    )
    snapshot = load_catalog_text(make_catalog(models, components=components), registry=registry_with_fake_adapters())
    assert snapshot.enabled_ids == ("native-zero", "native-one")
    assert [e.code for e in snapshot.errors].count("aligner_count") == 3


def test_component_id_with_dot_is_valid_when_quoted():
    components = """
[components."my.asr.v1"]
kind = "asr"
adapter = "qwen3_asr"
version = "v1"
repo_modelscope = "org/asr"
revision_modelscope = "rev"
"""
    snapshot = load_catalog_text(make_catalog("", components=components), registry=builtin_adapter_registry())
    assert list(snapshot.components) == ["my.asr.v1"]
    assert not snapshot.errors


# ---------------------------------------------------------------------------
# Fatal errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "this is not toml ===",
        "",
        "schema_version = 2",
        'schema_version = "1"',
        "schema_version = true",
        "foo = 1\nschema_version = 1",
        "schema_version = 1\ncomponents = []",
        "schema_version = 1\nmodels = {}",
        'schema_version = 1\n[[models]]\nid = "x"\n"syntax" = ',
    ],
)
def test_fatal_errors_raise_model_catalog_error(text):
    with pytest.raises(ModelCatalogError):
        load_catalog_text(text)


# ---------------------------------------------------------------------------
# Serialization / round trip
# ---------------------------------------------------------------------------


def test_serialize_roundtrip_keeps_valid_effective_catalog_and_drops_invalid_entries():
    models = "".join(
        [
            model_block("m1", "模型 一", ["asr-a", "aligner-a"], recommended=True, sort_order=10),
            model_block("m-bad", "Bad", ["does-not-exist"], sort_order=1),
            model_block("m2", "M2 \"quoted\"", ["asr-b", "aligner-a"], sort_order=20),
        ]
    )
    original = load_catalog_text(make_catalog(models))
    assert original.enabled_ids == ("m1", "m2")
    assert original.errors

    normalized = serialize_catalog(original)
    assert '[components."asr-a"]' in normalized  # dotted ids are quoted
    assert "m-bad" not in normalized
    reloaded = load_catalog_text(normalized)
    assert reloaded.errors == ()
    assert list(reloaded.components) == list(original.components)
    assert dict(reloaded.components) == dict(original.components)
    assert reloaded.models == original.models
    assert reloaded.enabled_ids == original.enabled_ids
    assert reloaded.default_model_id == original.default_model_id


def test_serialize_roundtrip_default_template():
    original = load_catalog_text(DEFAULT_TEMPLATE_TEXT)
    reloaded = load_catalog_text(serialize_catalog(original))
    assert reloaded.errors == ()
    assert reloaded.enabled_ids == original.enabled_ids
    assert dict(reloaded.components) == dict(original.components)


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------


def test_adapter_registry_builtin_and_operations():
    registry = builtin_adapter_registry()
    assert set(registry.names()) == {"qwen3_asr", "qwen3_forced_aligner"}
    asr = registry.get("qwen3_asr")
    aligner = registry.get("qwen3_forced_aligner")
    assert asr is not None and asr.kind is ComponentKind.ASR and asr.requires_aligner is True
    assert aligner is not None and aligner.kind is ComponentKind.ALIGNER and aligner.requires_aligner is False
    assert registry.get("missing") is None
    assert "qwen3_asr" in registry

    with pytest.raises(ValueError):
        registry.register(AdapterInfo("qwen3_asr", ComponentKind.ASR))
    registry.register(AdapterInfo("qwen3_asr", ComponentKind.ASR, requires_aligner=False), replace=True)
    assert registry.get("qwen3_asr").requires_aligner is False  # type: ignore[union-attr]

    copied = registry.copy()
    copied.register(AdapterInfo("extra", ComponentKind.ALIGNER))
    assert "extra" in copied
    assert "extra" not in registry

    with pytest.raises(ValueError):
        AdapterRegistry().register(AdapterInfo(" ", ComponentKind.ASR))
    with pytest.raises(TypeError):
        AdapterRegistry().register(AdapterInfo("x", "asr"))  # type: ignore[arg-type]
