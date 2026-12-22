"""Logging setup for the application.

Call :func:`configure_logging` once during startup (UI thread) and again with
a new ``log_file`` if the destination changes. Only handlers installed by
this module are replaced, so repeated calls do not duplicate output.
"""

from __future__ import annotations

import logging
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_HANDLER_MARK = "_voice2srt_handler"


def configure_logging(
    level: int = logging.INFO,
    log_file: Path | str | None = None,
    *,
    logger_name: str = "voice2srt",
) -> logging.Logger:
    """Configure and return the application logger.

    Args:
        level: Logging level for the logger and its handlers.
        log_file: Optional UTF-8 log file; parent directories are created.
        logger_name: Logger name (defaults to the package logger).
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    # Replace only our own handlers; leave handlers installed by tests/embedders alone.
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    setattr(stream_handler, _HANDLER_MARK, True)
    logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARK, True)
        logger.addHandler(file_handler)

    return logger


def shutdown_logging(logger_name: str = "voice2srt") -> None:
    """Close and remove handlers installed by :func:`configure_logging`."""
    logger = logging.getLogger(logger_name)
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARK, False):
            logger.removeHandler(handler)
            handler.close()


__all__ = ["configure_logging", "shutdown_logging"]
