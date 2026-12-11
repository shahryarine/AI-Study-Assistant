import time
import logging
from contextlib import contextmanager


@contextmanager
def track_time(operation_name: str, logger: logging.Logger):
    """
    A context manager to measure execution time and log start/end milestones.
    """
    logger.info(f"{operation_name}...")
    start_ns = time.perf_counter_ns()

    try:
        yield
    finally:
        end_ns = time.perf_counter_ns()
        elapsed_ms = (end_ns - start_ns) / 1_000_000
        logger.info(f"{operation_name} completed in {elapsed_ms:.2f} ms")