import json
import logging
import os
import re
import time
from typing import Any, Optional

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class OpenRouterClient:
    """
    Resilient HTTP client for communicating with OpenRouter's Chat Completions API.
    Supports automatic exponential backoff retries and explicit VPN/network error reporting.
    """

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
    DEFAULT_MODEL = "openrouter/free"
    DEFAULT_TEMPERATURE = 0.0
    RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = 90,
        temperature: Optional[float] = None,
        max_retries: int = 2,
        retry_delay: float = 1.5,
    ):
        """Initialize the OpenRouter client with environment fallbacks and retry settings."""
        self.model = (
            model
            or os.getenv("LLM_MODEL", "").strip()
            or os.getenv("OPENROUTER_MODEL", "").strip()
            or self.DEFAULT_MODEL
        )
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "").strip()
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        env_temp = os.getenv("LLM_TEMPERATURE", "").strip()
        self.temperature = (
            temperature
            if temperature is not None
            else (float(env_temp) if env_temp else self.DEFAULT_TEMPERATURE)
        )

        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")
        if not self.model:
            raise ValueError("Model name cannot be empty.")
        if self.timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("Temperature must be between 0.0 and 2.0.")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

    def _sleep_before_retry(self, attempt: int) -> None:
        """Apply exponential backoff between transient retry attempts."""
        if self.retry_delay > 0:
            time.sleep(self.retry_delay * (2**attempt))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        is_json_mode: bool = False,
    ) -> str:
        """Send prompts to OpenRouter with retry handling and return cleaned text."""
        if not system_prompt or not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")
        if not user_prompt or not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        if is_json_mode:
            payload["response_format"] = {"type": "json_object"}

        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )

                if response.status_code == 401:
                    raise ValueError("Invalid OPENROUTER_API_KEY (401 Unauthorized).")

                if response.status_code == 403:
                    raise RuntimeError(
                        "OpenRouter request failed: 403 Forbidden (verify VPN connection)."
                    )

                if (
                    response.status_code in self.RETRYABLE_STATUS_CODES
                    and attempt < self.max_retries
                ):
                    logger.warning(
                        f"Transient HTTP {response.status_code} from OpenRouter. "
                        f"Retrying ({attempt + 1}/{self.max_retries})..."
                    )
                    self._sleep_before_retry(attempt)
                    continue

                if response.status_code == 429:
                    raise RuntimeError("OpenRouter rate limit exceeded.")

                if response.status_code >= 500:
                    raise RuntimeError(
                        f"OpenRouter server error: {response.status_code}"
                    )

                response.raise_for_status()

                try:
                    data = response.json()
                except (json.JSONDecodeError, ValueError) as exc:
                    logger.error("Failed to decode JSON response from OpenRouter.")
                    raise RuntimeError(
                        "OpenRouter returned an invalid JSON response."
                    ) from exc

                if not isinstance(data, dict):
                    raise RuntimeError("Unexpected OpenRouter response structure.")

                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise RuntimeError(
                        "OpenRouter response does not contain valid choices."
                    )

                first_choice = choices[0]
                if not isinstance(first_choice, dict):
                    raise RuntimeError("Invalid choice structure in OpenRouter response.")

                message = first_choice.get("message")
                if not isinstance(message, dict):
                    raise RuntimeError("Missing message object in OpenRouter choice.")

                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError(
                        "OpenRouter response does not contain generated content."
                    )

                # Strip optional <think> blocks emitted by reasoning models
                cleaned_content = re.sub(
                    r"<think>.*?</think>", "", content, flags=re.DOTALL
                ).strip()

                return cleaned_content or content.strip()

            except requests.Timeout as exc:
                if attempt < self.max_retries:
                    logger.warning(
                        f"OpenRouter request timed out. Retrying ({attempt + 1}/{self.max_retries})..."
                    )
                    self._sleep_before_retry(attempt)
                    continue
                raise RuntimeError("OpenRouter request timed out.") from exc

            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    logger.warning(
                        f"Network error ({type(exc).__name__}). Retrying ({attempt + 1}/{self.max_retries})..."
                    )
                    self._sleep_before_retry(attempt)
                    continue
                raise RuntimeError(
                    f"OpenRouter request failed: {type(exc).__name__} (check internet/VPN)"
                ) from exc

        raise RuntimeError("OpenRouter request failed after maximum retries.")