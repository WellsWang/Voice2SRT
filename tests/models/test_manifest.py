from __future__ import annotations

import hashlib

import pytest

from voice2srt.models.manifest import (
    MANIFEST_FILENAME,
    CompleteManifest,
    ManifestFile,
    validate_relative_path,
)

pytestmark = pytest.mark.unit


def test_validate_relative_path_accepts_nested_posix_paths():
    pure = validate_relative_path("sub/dir/config.json")
    assert tuple(pure.parts) == ("sub", "dir", "config.json")


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/abs/path",
        "../escape",
        "a/../b",
        "./a",
        "a//b",
        "a/./b",
        "a\\b",
        "C:/drive",
        "C:relative",
        "trailing/",
        "a/b/",
    ],
)
def test_validate_relative_path_rejects_unsafe_or_noncanonical(path):
    with pytest.raises(ValueError):
        validate_relative_path(path)


def test_manifest_file_validation():
    digest = hashlib.sha256(b"x").hexdigest()
    entry = ManifestFile("a/b.txt", 1, digest.upper())
    assert entry.sha256 == digest  # normalized to lowercase by regex match? stored as passed unless lower
    with pytest.raises(ValueError):
        ManifestFile("a.txt", -1, digest)
    with pytest.raises(ValueError):
        ManifestFile("a.txt", 1, "abc")
    with pytest.raises(ValueError):
        ManifestFile("../a.txt", 1, digest)
    with pytest.raises(ValueError):
        ManifestFile("a.txt", True, digest)  # type: ignore[arg-type]


def test_complete_manifest_roundtrip_and_sorting(tmp_path):
    sha_x = hashlib.sha256(b"x").hexdigest()
    sha_y = hashlib.sha256(b"yy").hexdigest()
    manifest = CompleteManifest(
        component_id="qwen3-asr-1.7b",
        version="2026-12-22-m0",
        source="modelscope",
        repo="Qwen/Qwen3-ASR-1.7B",
        revision="a04930dbe5419bfee073f7cade734f572689a3a8",
        completed_at="2026-12-22T00:00:00Z",
        files=(ManifestFile("z.txt", 2, sha_y), ManifestFile("a.txt", 1, sha_x)),
    )
    assert [f.path for f in manifest.files] == ["a.txt", "z.txt"]

    path = tmp_path / MANIFEST_FILENAME
    manifest.write(path)
    loaded = CompleteManifest.read(path)
    assert loaded == manifest
    assert loaded.to_dict()["files"][0] == {"path": "a.txt", "size": 1, "sha256": sha_x}


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.pop("component_id"), "component_id"),
        (lambda d: d.update(version=" "), "version"),
        (lambda d: d.update(files=[]), "files"),
        (lambda d: d.update(files=[{"path": "../x", "size": 1, "sha256": "0" * 64}]), "相对路径"),
        (
            lambda d: d.update(
                files=[
                    {"path": "a", "size": 1, "sha256": "0" * 64},
                    {"path": "a", "size": 1, "sha256": "0" * 64},
                ]
            ),
            "重复",
        ),
        (lambda d: d.update(files=[{"path": "a", "size": 1, "sha256": "zz"}]), "sha256"),
        (lambda d: d.update(completed_at=""), "completed_at"),
    ],
)
def test_complete_manifest_from_dict_rejects_invalid_data(mutate, match):
    sha = hashlib.sha256(b"x").hexdigest()
    data = {
        "schema_version": 1,
        "component_id": "c",
        "version": "v1",
        "source": "modelscope",
        "repo": "org/repo",
        "revision": "rev",
        "completed_at": "2026-12-22T00:00:00Z",
        "files": [{"path": "a.txt", "size": 1, "sha256": sha}],
    }
    mutate(data)
    with pytest.raises(ValueError, match=match):
        CompleteManifest.from_dict(data)


def test_complete_manifest_read_invalid_json(tmp_path):
    path = tmp_path / "complete.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        CompleteManifest.read(path)
