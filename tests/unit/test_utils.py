
import logging

import pytest

from rag.utils import track_time


def test_track_time_logs_completion(caplog):
    logger = logging.getLogger("test_logger")

    with caplog.at_level(logging.INFO):
        with track_time("Test operation", logger):
            pass

    assert "Test operation..." in caplog.text
    assert "Test operation completed in" in caplog.text


def test_track_time_logs_completion_after_error(caplog):
    logger = logging.getLogger("test_logger")

    with caplog.at_level(logging.INFO):
        with pytest.raises(ValueError):
            with track_time("Test operation", logger):
                raise ValueError("Test error")

    assert "Test operation completed in" in caplog.text
