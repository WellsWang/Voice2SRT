from __future__ import annotations

from pathlib import Path

import pytest

import voice2srt.subtitle.srt as srt_module
from voice2srt.core.errors import OutputExistsError, OutputWriteError, SrtValidationError
from voice2srt.subtitle.srt import (
    SrtCue,
    SrtWriter,
    WriteResult,
    fit_cue_durations,
    format_timestamp,
    samples_to_ms,
    validate_cues,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Time base
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("samples", "expected_ms"),
    [
        (0, 0),
        (1, 0),
        (7, 0),
        (8, 1),  # 0.5 ms rounds up
        (16, 1),
        (24, 2),  # 1.5 ms rounds up
        (80, 5),
        (16000, 1000),
        (16286976, 1017936),  # full samples/sample.mp3 at 16 kHz
        (16_000 * 3600 + 8, 3_600_001),
    ],
)
def test_samples_to_ms_integer_rounding(samples, expected_ms):
    assert samples_to_ms(samples) == expected_ms


def test_samples_to_ms_rejects_invalid_values():
    with pytest.raises(ValueError):
        samples_to_ms(-1)
    with pytest.raises(TypeError):
        samples_to_ms(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        samples_to_ms(True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "00:00:00,000"),
        (1, "00:00:00,001"),
        (999, "00:00:00,999"),
        (1000, "00:00:01,000"),
        (59_999, "00:00:59,999"),
        (60_000, "00:01:00,000"),
        (3_723_004, "01:02:03,004"),
        (359_999_999, "99:59:59,999"),
        (360_000_000, "100:00:00,000"),
    ],
)
def test_format_timestamp(ms, expected):
    assert format_timestamp(ms) == expected


def test_format_timestamp_rejects_negative_and_non_integer():
    with pytest.raises(ValueError):
        format_timestamp(-1)
    with pytest.raises(TypeError):
        format_timestamp(1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Cue construction and validation
# ---------------------------------------------------------------------------


def test_cue_from_text_normalizes_newlines_and_outer_blank_lines():
    cue = SrtCue.from_text(10, 20, "\n 你好  \r\n世界\t\r\n\n")
    assert cue.lines == (" 你好", "世界")
    assert cue.text == " 你好\n世界"


def test_cue_from_text_keeps_internal_blank_lines_for_validation():
    cue = SrtCue.from_text(0, 100, "first\n\nsecond")
    assert cue.lines == ("first", "", "second")
    with pytest.raises(SrtValidationError):
        validate_cues([cue], 100)


def test_cue_post_init_converts_lines_to_tuple_and_rejects_str():
    cue = SrtCue(0, 100, ["a", "b"])  # type: ignore[arg-type]
    assert cue.lines == ("a", "b")
    with pytest.raises(TypeError):
        SrtCue(0, 100, "not a sequence of lines")


def test_validate_cues_accepts_valid_adjacent_and_gapped_cues():
    cues = (
        SrtCue(0, 1000, ("first",)),
        SrtCue(1000, 2000, ("second", "line two")),
        SrtCue(2500, 3000, ("third",)),
    )
    validate_cues(cues, 3000)


@pytest.mark.parametrize(
    ("cues", "total_ms"),
    [
        ([], 1000),
        ([SrtCue(0, 100, ("a",))], 0),
        ([SrtCue(-1, 100, ("a",))], 1000),
        ([SrtCue(0, 1001, ("a",))], 1000),
        ([SrtCue(100, 100, ("a",))], 1000),
        ([SrtCue(200, 100, ("a",))], 1000),
        ([SrtCue(0, 500, ("a",)), SrtCue(499, 600, ("b",))], 1000),
        ([SrtCue(0, 100, ())], 1000),
        ([SrtCue(0, 100, ("",))], 1000),
        ([SrtCue(0, 100, ("   ",))], 1000),
        ([SrtCue(0, 100, ("a\nb",))], 1000),
        ([SrtCue(0, 100, ("a\rb",))], 1000),
    ],
)
def test_validate_cues_rejects_invariant_violations(cues, total_ms):
    with pytest.raises(SrtValidationError):
        validate_cues(cues, total_ms)


def test_validate_cues_rejects_non_cue_items():
    with pytest.raises(SrtValidationError):
        validate_cues(["not a cue"], 1000)  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Zero-duration repair helper
# ---------------------------------------------------------------------------


def test_fit_cue_durations_extends_forward_into_gap():
    cues = [
        SrtCue(100, 100, ("a",)),
        SrtCue(500, 700, ("b",)),
    ]
    fitted = fit_cue_durations(cues, 1000)
    assert fitted == (SrtCue(100, 101, ("a",)), SrtCue(500, 700, ("b",)))


def test_fit_cue_durations_extends_zero_cue_at_start():
    cues = [SrtCue(0, 0, ("a",)), SrtCue(500, 700, ("b",))]
    assert fit_cue_durations(cues, 1000)[0] == SrtCue(0, 1, ("a",))


def test_fit_cue_durations_moves_zero_cue_at_end_backwards():
    cues = [SrtCue(0, 900, ("a",)), SrtCue(1000, 1000, ("b",))]
    fitted = fit_cue_durations(cues, 1000)
    assert fitted[0] == SrtCue(0, 900, ("a",))
    assert fitted[1] == SrtCue(999, 1000, ("b",))


def test_fit_cue_durations_rejects_unrepairable_zero_cue_at_end():
    cues = [SrtCue(0, 1000, ("a",)), SrtCue(1000, 1000, ("b",))]
    with pytest.raises(SrtValidationError):
        fit_cue_durations(cues, 1000)


def test_fit_cue_durations_rejects_zero_cue_with_no_room_in_any_direction():
    # Starts at 0 and the next cue also starts at 0: cannot extend forward or borrow backward.
    cues = [SrtCue(0, 0, ("a",)), SrtCue(0, 300, ("b",))]
    with pytest.raises(SrtValidationError):
        fit_cue_durations(cues, 1000)


def test_fit_cue_durations_can_borrow_before_crowded_zero_cue():
    # Zero cue at 100 is immediately followed by a cue at 100, but it can move its start to 99.
    cues = [SrtCue(100, 100, ("a",)), SrtCue(100, 300, ("b",))]
    assert fit_cue_durations(cues, 1000) == (SrtCue(99, 100, ("a",)), SrtCue(100, 300, ("b",)))


def test_fit_cue_durations_rejects_reversed_cue():
    with pytest.raises(SrtValidationError):
        fit_cue_durations([SrtCue(200, 100, ("a",))], 1000)


def test_fit_cue_durations_returns_valid_cues_unchanged():
    cues = (SrtCue(0, 100, ("a",)), SrtCue(100, 250, ("b",)))
    assert fit_cue_durations(cues, 1000) == cues


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_serialize_exact_srt_bytes_with_bom_and_crlf():
    cues = [
        SrtCue.from_text(1240, 3860, "今天，我们去公园。"),
        SrtCue.from_text(4520, 5900, "Hello  \nworld\t"),
    ]
    payload = (
        "1\r\n"
        "00:00:01,240 --> 00:00:03,860\r\n"
        "今天，我们去公园。\r\n"
        "\r\n"
        "2\r\n"
        "00:00:04,520 --> 00:00:05,900\r\n"
        "Hello\r\n"
        "world\r\n"
        "\r\n"
    )
    data = SrtWriter.serialize(cues, 6000)
    assert data == b"\xef\xbb\xbf" + payload.encode("utf-8")


def test_serialize_trims_trailing_spaces_and_tabs_per_line():
    cue = SrtCue(0, 100, ("line one  \t", "\tline two\t"))
    text = SrtWriter.serialize([cue], 1000).decode("utf-8-sig")
    assert text == "1\r\n00:00:00,000 --> 00:00:00,100\r\nline one\r\n\tline two\r\n\r\n"


def test_serialize_rejects_invalid_cues_before_any_io(tmp_path):
    target = tmp_path / "out.srt"
    with pytest.raises(SrtValidationError):
        SrtWriter.write([SrtCue(100, 100, ("zero",))], target, 1000)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Atomic writer
# ---------------------------------------------------------------------------


def test_writer_creates_parents_and_writes_bom_crlf_file(tmp_path):
    target = tmp_path / "nested" / "dir" / "result.srt"
    cues = [
        SrtCue.from_text(1240, 3860, "第一行\n第二行"),
        SrtCue.from_text(4520, 5900, "Second cue"),
    ]
    result = SrtWriter.write(cues, target, 6000)

    assert isinstance(result, WriteResult)
    assert result.path == target
    assert result.cue_count == 2
    data = target.read_bytes()
    assert result.bytes_written == len(data)
    assert data.startswith(b"\xef\xbb\xbf")
    assert data.endswith(b"\r\n\r\n")
    assert b"\n" not in data.replace(b"\r\n", b"")  # no bare LF
    text = data.decode("utf-8-sig")
    assert "1\r\n00:00:01,240 --> 00:00:03,860\r\n第一行\r\n第二行\r\n\r\n" in text
    assert not (target.parent / f".{target.name}.tmp").exists()


def test_writer_refuses_existing_target_without_overwrite(tmp_path):
    target = tmp_path / "meeting.srt"
    target.write_text("original content", encoding="utf-8")
    cues = [SrtCue.from_text(0, 1000, "new")]
    with pytest.raises(OutputExistsError) as excinfo:
        SrtWriter.write(cues, target, 2000)
    assert excinfo.value.path == target
    assert target.read_text(encoding="utf-8") == "original content"
    assert not (tmp_path / ".meeting.srt.tmp").exists()


def test_writer_overwrites_when_explicitly_allowed(tmp_path):
    target = tmp_path / "meeting.srt"
    target.write_text("original content", encoding="utf-8")
    cues = [SrtCue.from_text(0, 1000, "new")]
    result = SrtWriter.write(cues, target, 2000, overwrite=True)
    assert result.cue_count == 1
    # Decode bytes directly: Path.read_text() would translate CRLF via universal newlines.
    assert target.read_bytes().decode("utf-8-sig") == "1\r\n00:00:00,000 --> 00:00:01,000\r\nnew\r\n\r\n"


def test_writer_rejects_directory_target(tmp_path):
    target = tmp_path / "meeting.srt"
    target.mkdir()
    with pytest.raises(OutputWriteError):
        SrtWriter.write([SrtCue.from_text(0, 1000, "x")], target, 2000, overwrite=True)


def test_writer_create_parents_false_missing_dir(tmp_path):
    target = tmp_path / "missing" / "meeting.srt"
    with pytest.raises(OutputWriteError):
        SrtWriter.write([SrtCue.from_text(0, 1000, "x")], target, 2000, create_parents=False)
    assert not target.exists()


def test_writer_failure_preserves_existing_target_and_cleans_temp(tmp_path, monkeypatch):
    target = tmp_path / "meeting.srt"
    target.write_text("original content", encoding="utf-8")

    def failing_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(srt_module.os, "replace", failing_replace)
    with pytest.raises(OutputWriteError):
        SrtWriter.write([SrtCue.from_text(0, 1000, "new")], target, 2000, overwrite=True)

    assert target.read_text(encoding="utf-8") == "original content"
    assert not (tmp_path / ".meeting.srt.tmp").exists()


def test_writer_handles_zero_duration_cues_only_after_repair(tmp_path):
    target = tmp_path / "zero.srt"
    raw = [SrtCue(100, 100, ("zero",)), SrtCue(300, 500, ("next",))]
    with pytest.raises(SrtValidationError):
        SrtWriter.write(raw, target, 1000, overwrite=True)
    assert not target.exists()

    repaired = fit_cue_durations(raw, 1000)
    SrtWriter.write(repaired, target, 1000, overwrite=True)
    text = target.read_bytes().decode("utf-8-sig")
    assert "00:00:00,100 --> 00:00:00,101\r\nzero" in text


def test_writer_unicode_path_and_text(tmp_path):
    target = tmp_path / "输出 目录" / "第1讲 字幕.srt"
    cues = [SrtCue.from_text(0, 1000, "中文 + café + 日本語")]
    SrtWriter.write(cues, target, 2000)
    assert "café" in target.read_text(encoding="utf-8-sig")
