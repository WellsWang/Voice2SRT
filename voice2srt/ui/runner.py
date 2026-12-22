"""Background execution abstraction for the UI controller.

The real app uses :class:`ThreadRunner`; tests substitute a manual runner so
worker steps can be executed and asserted deterministically without sleeping.
Workers communicate only by putting immutable events on the controller's
queue (and by setting a ``threading.Event`` for cancellation).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable


@runtime_checkable
class BackgroundRunner(Protocol):
    def submit(self, work: Callable[[], None]) -> None: ...

    def shutdown(self, timeout: float = 2.0) -> None: ...


class ThreadRunner:
    """Runs each submitted callable in its own daemon thread."""

    def __init__(self) -> None:
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._closed = False

    def submit(self, work: Callable[[], None]) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("ThreadRunner is shut down")
            self._threads = [t for t in self._threads if t.is_alive()]
            thread = threading.Thread(target=work, name="voice2srt-worker", daemon=True)
            self._threads.append(thread)
            thread.start()

    def shutdown(self, timeout: float = 2.0) -> None:
        with self._lock:
            self._closed = True
            threads = list(self._threads)
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in threads:
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)

    @property
    def active_threads(self) -> int:
        with self._lock:
            return sum(1 for t in self._threads if t.is_alive())


__all__ = ["BackgroundRunner", "ThreadRunner"]
