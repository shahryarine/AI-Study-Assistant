
import logging

import pytest
import requests
from unittest.mock import MagicMock

from app.ui_utils import (
    StreamlitUIHandler,
    handle_ui_error,
    attach_ui_logger,
    detach_ui_logger
)


def test_handle_connection_error(monkeypatch):
    error = MagicMock()
    monkeypatch.setattr("app.ui_utils.st.error", error)

    handle_ui_error(requests.ConnectionError())

    error.assert_called_once()


def test_handle_rate_limit_error(monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr("app.ui_utils.st.warning", warning)

    handle_ui_error(Exception("429 rate limit"))

    warning.assert_called_once()


def test_handle_timeout_error(monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr("app.ui_utils.st.warning", warning)

    handle_ui_error(Exception("Request timeout"))

    warning.assert_called_once()


def test_handle_value_error(monkeypatch):
    warning = MagicMock()
    monkeypatch.setattr("app.ui_utils.st.warning", warning)

    handle_ui_error(ValueError("Invalid input"))

    warning.assert_called_once_with("Invalid Input: Invalid input")


def test_handle_unexpected_error(monkeypatch):
    error = MagicMock()
    monkeypatch.setattr("app.ui_utils.st.error", error)

    handle_ui_error(Exception("Unexpected"))

    error.assert_called_once()


def test_streamlit_ui_handler_emit():
    container = MagicMock()
    handler = StreamlitUIHandler(container)

    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname="test.py",
        lineno=1,
        msg="Test log",
        args=(),
        exc_info=None
    )

    handler.emit(record)

    container.markdown.assert_called_once_with("- Test log")


def test_attach_and_detach_ui_logger():
    root_logger = logging.getLogger()

    container = MagicMock()
    handler = attach_ui_logger(container)

    assert handler in root_logger.handlers

    detach_ui_logger(handler)

    assert handler not in root_logger.handlers
