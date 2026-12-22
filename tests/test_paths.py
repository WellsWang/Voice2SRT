from __future__ import annotations

from pathlib import Path

import pytest

from voice2srt.core.errors import OutputExistsError, OutputPathError
from voice2srt.paths import (
    is_supported_audio,
    prepare_output_target,
    resolve_output_path,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.mp3", True),
        ("a.MP3", True),
        ("a.wav", True),
        ("a.WaV", True),
        ("a.mp4", False),
        ("a.flac", False),
        ("a.mp3.bak", False),
        ("no_extension", False),
    ],
)
def test_is_supported_audio(name, expected):
    assert is_supported_audio(name) is expected


def test_resolve_output_path_default_directory():
    assert resolve_output_path(Path(r"D:\media\meeting.mp3"), None) == Path(r"D:\media\meeting.srt")


def test_resolve_output_path_custom_directory():
    assert resolve_output_path(Path(r"D:\media\meeting.wav"), Path(r"E:\subs")) == Path(r"E:\subs\meeting.srt")


def test_resolve_output_path_keeps_dots_spaces_and_unicode():
    audio = Path(r"D:\课程 资料\第 1 讲.v2.final.mp3")
    assert resolve_output_path(audio, None) == Path(r"D:\课程 资料\第 1 讲.v2.final.srt")
    custom = Path(r"D:\输出 目录\子目录")
    assert resolve_output_path(audio, custom) == custom / "第 1 讲.v2.final.srt"


def test_prepare_output_target_default_creates_nothing_unexpected(tmp_path):
    audio = tmp_path / "meeting.mp3"
    audio.write_bytes(b"fake audio")
    target = prepare_output_target(audio, None)
    assert target == tmp_path / "meeting.srt"
    assert not target.exists()


def test_prepare_output_target_creates_custom_directory(tmp_path):
    audio = tmp_path / "meeting.mp3"
    out_dir = tmp_path / "new" / "subs"
    target = prepare_output_target(audio, out_dir)
    assert target == out_dir / "meeting.srt"
    assert out_dir.is_dir()


def test_prepare_output_target_create_dir_false_rejects_missing_parent(tmp_path):
    audio = tmp_path / "meeting.mp3"
    out_dir = tmp_path / "missing"
    with pytest.raises(OutputPathError):
        prepare_output_target(audio, out_dir, create_dir=False)
    assert not out_dir.exists()


def test_prepare_output_target_custom_dir_is_file(tmp_path):
    audio = tmp_path / "meeting.mp3"
    blocker = tmp_path / "blocked"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(OutputPathError):
        prepare_output_target(audio, blocker)


def test_prepare_output_target_existing_without_confirmer_raises(tmp_path):
    audio = tmp_path / "meeting.wav"
    target = tmp_path / "meeting.srt"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(OutputExistsError) as excinfo:
        prepare_output_target(audio, None)
    assert excinfo.value.path == target
    assert target.read_text(encoding="utf-8") == "old"


def test_prepare_output_target_existing_declined_returns_none(tmp_path):
    audio = tmp_path / "meeting.wav"
    target = tmp_path / "meeting.srt"
    target.write_text("old", encoding="utf-8")
    seen: list[Path] = []

    def decline(path: Path) -> bool:
        seen.append(path)
        return False

    result = prepare_output_target(audio, None, confirm_overwrite=decline)
    assert result is None
    assert seen == [target]
    assert target.read_text(encoding="utf-8") == "old"


def test_prepare_output_target_existing_confirmed_returns_target(tmp_path):
    audio = tmp_path / "meeting.wav"
    target = tmp_path / "meeting.srt"
    target.write_text("old", encoding="utf-8")
    seen: list[Path] = []

    def accept(path: Path) -> bool:
        seen.append(path)
        return True

    result = prepare_output_target(audio, None, confirm_overwrite=accept)
    assert result == target
    assert seen == [target]


def test_prepare_output_target_does_not_prompt_when_target_absent(tmp_path):
    audio = tmp_path / "meeting.wav"
    calls: list[Path] = []

    def should_not_be_called(path: Path) -> bool:
        calls.append(path)
        return True

    target = prepare_output_target(audio, None, confirm_overwrite=should_not_be_called)
    assert target == tmp_path / "meeting.srt"
    assert calls == []


def test_prepare_output_target_directory_at_target_raises(tmp_path):
    audio = tmp_path / "meeting.wav"
    target = tmp_path / "meeting.srt"
    target.mkdir()
    with pytest.raises(OutputPathError):
        prepare_output_target(audio, None, confirm_overwrite=lambda _p: True)
