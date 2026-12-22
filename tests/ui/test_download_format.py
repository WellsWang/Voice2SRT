from __future__ import annotations

import pytest

from voice2srt.core.events import DownloadProgressEvent
from voice2srt.ui.download_dialog import (
    format_bytes,
    format_eta,
    format_progress_bytes,
    format_speed,
)

pytestmark = pytest.mark.unit


def _progress(
    *,
    downloaded: int,
    total: int | None,
    speed: float | None = None,
    component_downloaded: int | None = None,
    component_total: int | None = 100,
) -> DownloadProgressEvent:
    comp_total = component_total
    comp_done = downloaded if component_downloaded is None else component_downloaded
    if comp_total is not None:
        comp_done = min(comp_done, comp_total)
    return DownloadProgressEvent(
        component_id="qwen3-asr-0.6b",
        component_index=1,
        component_count=2,
        bytes_downloaded=comp_done,
        bytes_total=comp_total,
        overall_bytes_downloaded=downloaded,
        overall_bytes_total=total,
        speed_bps=speed,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "大小未知"),
        (0, "0 B"),
        (1, "1 B"),
        (1023, "1023 B"),
        (1024, "1.0 KB"),
        (1024**2, "1.0 MB"),
        (int(1.5 * 1024**3), "1.5 GB"),
        (2 * 1024**4, "2.0 TB"),
    ],
)
def test_format_bytes(value, expected):
    assert format_bytes(value) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (None, ""),
        (-1, ""),
        (float("inf"), ""),
        (0, "0 秒"),
        (10, "10 秒"),
        (59.4, "59 秒"),
        (59.6, "1 分 00 秒"),
        (65, "1 分 05 秒"),
        (3661, "1 小时 1 分 1 秒"),
    ],
)
def test_format_eta(seconds, expected):
    assert format_eta(seconds) == expected


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (None, ""),
        (0, ""),
        (-5, ""),
        (1024, "1.0 KB/s"),
        (5 * 1024**2, "5.0 MB/s"),
    ],
)
def test_format_speed(speed, expected):
    assert format_speed(speed) == expected


def test_format_progress_bytes_known_total_speed_and_eta():
    event = _progress(
        downloaded=50 * 1024**2,
        total=100 * 1024**2,
        speed=5.0 * 1024**2,
    )
    assert (
        format_progress_bytes(event)
        == "已下载 50.0 MB / 100.0 MB · 5.0 MB/s · 预计剩余 10 秒"
    )


def test_format_progress_bytes_unknown_total_and_unknown_speed():
    event = _progress(downloaded=50, total=None, speed=None, component_total=None)
    assert format_progress_bytes(event) == "已下载 50 B"


def test_format_progress_bytes_without_speed_but_known_total():
    event = _progress(downloaded=1024, total=2048, speed=None)
    assert format_progress_bytes(event) == "已下载 1.0 KB / 2.0 KB"


def test_format_progress_bytes_completed_with_zero_speed_has_no_eta():
    event = _progress(downloaded=100 * 1024**2, total=100 * 1024**2, speed=0.0)
    assert format_progress_bytes(event) == "已下载 100.0 MB / 100.0 MB"
