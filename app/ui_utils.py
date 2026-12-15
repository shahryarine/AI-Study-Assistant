import logging
import requests
import streamlit as st


class StreamlitUIHandler(logging.Handler):
    """Custom logging handler that streams log records into a Streamlit status container."""

    def __init__(self, ui_container):
        super().__init__()
        self.ui_container = ui_container

    def emit(self, record):
        msg = self.format(record)
        self.ui_container.markdown(f"- {msg}")


def handle_ui_error(error: Exception) -> None:
    """Display actionable, user-friendly error messages in the Streamlit interface."""
    error_msg = str(error).lower()
    network_indicators = (
        "connection",
        "connectionerror",
        "proxyerror",
        "sslerror",
        "403",
        "vpn",
    )

    if (
        isinstance(error, (ConnectionError, requests.exceptions.ConnectionError))
        or any(indicator in error_msg for indicator in network_indicators)
    ):
        st.error(
            "Network / VPN Error: Unable to reach the AI server. "
            "Please check your internet and VPN connection and try again."
        )
    elif "429" in error_msg or "rate limit" in error_msg:
        st.warning("The AI server is currently busy. Please wait a few seconds and retry.")
    elif (
        isinstance(error, (TimeoutError, requests.exceptions.Timeout))
        or "timeout" in error_msg
        or "timed out" in error_msg
    ):
        st.warning("The request took too long. The server or network might be overloaded.")
    elif isinstance(error, ValueError):
        st.warning(f"Invalid Input: {str(error)}")
    else:
        st.error("An unexpected error occurred. Please check your configuration and retry.")
        logging.error(f"Unhandled UI Exception: {str(error)}")


def attach_ui_logger(status_container) -> StreamlitUIHandler:
    """Attach a StreamlitUIHandler to the root logger, replacing any stale instances."""
    root_logger = logging.getLogger()
    for existing in list(root_logger.handlers):
        if isinstance(existing, StreamlitUIHandler):
            root_logger.removeHandler(existing)

    ui_handler = StreamlitUIHandler(status_container)
    ui_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger.addHandler(ui_handler)
    root_logger.setLevel(logging.INFO)
    return ui_handler


def detach_ui_logger(ui_handler: StreamlitUIHandler) -> None:
    """Detach the temporary StreamlitUIHandler from the root logger."""
    logging.getLogger().removeHandler(ui_handler)