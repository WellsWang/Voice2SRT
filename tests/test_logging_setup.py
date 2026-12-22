from __future__ import annotations

import logging

import pytest

from voice2srt.logging_setup import configure_logging, shutdown_logging

pytestmark = pytest.mark.unit


def _our_handlers(logger: logging.Logger):
    return [h for h in logger.handlers if getattr(h, "_voice2srt_handler", False)]


def test_configure_logging_writes_utf8_file_and_replaces_own_handlers(tmp_path):
    logger_name = "voice2srt.test_logging"
    first_log = tmp_path / "logs" / "first.log"
    try:
        logger = configure_logging(logging.DEBUG, first_log, logger_name=logger_name)
        assert logger.propagate is False
        assert len(_our_handlers(logger)) == 2
        logger.info("你好 hello")
        logger.debug("debug detail")

        first_text = first_log.read_text(encoding="utf-8")
        assert "你好 hello" in first_text
        assert "debug detail" in first_text
        assert "DEBUG" in first_text

        second_log = tmp_path / "other" / "second.log"
        same_logger = configure_logging(logging.WARNING, second_log, logger_name=logger_name)
        assert same_logger is logger
        assert len(_our_handlers(logger)) == 2  # old handlers closed and removed

        logger.warning("only warning")
        logger.info("ignored info")
        second_text = second_log.read_text(encoding="utf-8")
        assert "only warning" in second_text
        assert "ignored info" not in second_text
        assert "only warning" not in first_log.read_text(encoding="utf-8")
    finally:
        shutdown_logging(logger_name)


def test_configure_logging_without_file_has_only_stream_handler(tmp_path):
    logger_name = "voice2srt.test_logging_stream"
    try:
        logger = configure_logging(logging.INFO, None, logger_name=logger_name)
        handlers = _our_handlers(logger)
        assert len(handlers) == 1
        logger.info("stream only")
    finally:
        shutdown_logging(logger_name)
    assert logger.handlers == []


def test_shutdown_logging_keeps_foreign_handlers(tmp_path):
    logger_name = "voice2srt.test_logging_foreign"
    foreign = logging.NullHandler()
    logger = logging.getLogger(logger_name)
    logger.addHandler(foreign)
    try:
        configure_logging(logging.INFO, tmp_path / "x.log", logger_name=logger_name)
        shutdown_logging(logger_name)
        assert foreign in logger.handlers
        assert _our_handlers(logger) == []
    finally:
        logger.removeHandler(foreign)
