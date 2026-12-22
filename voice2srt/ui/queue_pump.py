"""Tk main-thread event pump for a ``queue.Queue``.

Background workers put events on the queue; the pump drains a bounded number
of events per Tk tick using ``root.after`` so the UI stays responsive. Events
are always handled on the Tk main thread.
"""

from __future__ import annotations

import logging
import queue
import tkinter as tk
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


class QueuePump:
    """Periodically drains ``event_queue`` and invokes ``handler`` per event."""

    def __init__(
        self,
        root: tk.Misc,
        event_queue: "queue.Queue[Any]",
        handler: Callable[[Any], None],
        *,
        interval_ms: int = 50,
        max_events_per_tick: int = 100,
    ) -> None:
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")
        if max_events_per_tick <= 0:
            raise ValueError("max_events_per_tick must be positive")
        self._root = root
        self._queue = event_queue
        self._handler = handler
        self._interval_ms = int(interval_ms)
        self._max_events = int(max_events_per_tick)
        self._after_id: str | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._schedule()

    def stop(self) -> None:
        self._running = False
        if self._after_id is not None:
            try:
                self._root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def poll_now(self) -> int:
        """Drain up to ``max_events_per_tick`` events immediately (main thread only).

        Returns the number of events taken from the queue. Handler exceptions
        are logged and never prevent later events from being processed.
        """
        processed = 0
        while processed < self._max_events:
            try:
                event = self._queue.get_nowait()
            except queue.Empty:
                break
            processed += 1
            try:
                self._handler(event)
            except Exception:  # noqa: BLE001 - a UI handler error must not kill the pump
                logger.exception("unhandled error while processing worker event %r", event)
        return processed

    def _schedule(self) -> None:
        if not self._running:
            return
        try:
            self._after_id = self._root.after(self._interval_ms, self._tick)
        except tk.TclError:
            self._running = False
            self._after_id = None

    def _tick(self) -> None:
        self._after_id = None
        if not self._running:
            return
        self.poll_now()
        if self._running:
            self._schedule()


__all__ = ["QueuePump"]
