from __future__ import annotations

import queue
import time
import tkinter as tk

import pytest

from voice2srt.ui.queue_pump import QueuePump

pytestmark = pytest.mark.unit


@pytest.fixture
def tk_root():
    last_error = None
    root = None
    for _attempt in range(5):
        try:
            root = tk.Tk()
            break
        except tk.TclError as exc:  # pragma: no cover - depends on display availability
            last_error = exc
            time.sleep(0.1)
    if root is None:
        pytest.skip(f"Tk is not available: {last_error}")
    root.withdraw()
    try:
        yield root
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def test_queue_pump_poll_now_is_bounded_and_survives_handler_errors(tk_root):
    events: "queue.Queue[int]" = queue.Queue()
    for value in range(1, 6):
        events.put(value)
    handled: list[int] = []

    def handler(value: int) -> None:
        if value == 2:
            raise RuntimeError("handler bug")
        handled.append(value)

    pump = QueuePump(tk_root, events, handler, interval_ms=10, max_events_per_tick=3)
    assert pump.poll_now() == 3
    assert handled == [1, 3]
    assert pump.poll_now() == 2
    assert handled == [1, 3, 4, 5]
    assert pump.poll_now() == 0


def test_queue_pump_start_processes_events_via_root_after_and_stop_halts(tk_root):
    events: "queue.Queue[str]" = queue.Queue()
    handled: list[str] = []
    pump = QueuePump(tk_root, events, handled.append, interval_ms=5)
    pump.start()
    assert pump.running is True

    events.put("a")
    deadline = time.monotonic() + 1.0
    while not handled and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.005)
    assert handled == ["a"]

    pump.stop()
    assert pump.running is False
    events.put("b")
    tk_root.update()
    time.sleep(0.03)
    tk_root.update()
    assert handled == ["a"]  # stopped pump no longer drains


def test_queue_pump_start_is_idempotent_and_validates_arguments(tk_root):
    events: "queue.Queue[int]" = queue.Queue()
    pump = QueuePump(tk_root, events, lambda _e: None, interval_ms=10)
    pump.start()
    pump.start()
    pump.stop()
    pump.stop()  # harmless

    with pytest.raises(ValueError):
        QueuePump(tk_root, events, lambda _e: None, interval_ms=0)
    with pytest.raises(ValueError):
        QueuePump(tk_root, events, lambda _e: None, max_events_per_tick=0)
