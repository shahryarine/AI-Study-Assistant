from unittest.mock import MagicMock

import pytest
import requests

from rag.generator import OpenRouterClient


@pytest.fixture
def client():
    return OpenRouterClient(
        model="test-model",
        api_key="test-key",
        base_url="https://example.com",
        timeout=10,
        temperature=0.0,
        max_retries=0,
    )


def mock_response(data, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = data
    response.raise_for_status.return_value = None
    return response


def test_generate_success(client, monkeypatch):
    response = mock_response({
        "choices": [
            {
                "message": {
                    "content": "Generated answer"
                }
            }
        ]
    })

    post = MagicMock(return_value=response)
    monkeypatch.setattr("rag.generator.requests.post", post)

    result = client.generate("System prompt", "User prompt")

    assert result == "Generated answer"
    post.assert_called_once()


def test_generate_sends_correct_payload(client, monkeypatch):
    response = mock_response({
        "choices": [{"message": {"content": "Answer"}}]
    })

    post = MagicMock(return_value=response)
    monkeypatch.setattr("rag.generator.requests.post", post)

    client.generate("System", "User", is_json_mode=True)

    payload = post.call_args.kwargs["json"]

    assert payload["model"] == "test-model"
    assert payload["temperature"] == 0.0
    assert payload["messages"][0]["content"] == "System"
    assert payload["response_format"] == {"type": "json_object"}


def test_empty_system_prompt(client):
    with pytest.raises(ValueError):
        client.generate("", "User prompt")


def test_empty_user_prompt(client):
    with pytest.raises(ValueError):
        client.generate("System prompt", "")


def test_rate_limit_error(client, monkeypatch):
    response = mock_response({}, status_code=429)

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="rate limit"):
        client.generate("System", "User")


def test_server_error(client, monkeypatch):
    response = mock_response({}, status_code=500)

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="server error"):
        client.generate("System", "User")


def test_forbidden_vpn_error(client, monkeypatch):
    response = mock_response({}, status_code=403)

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="403 Forbidden"):
        client.generate("System", "User")


def test_retries_on_transient_connection_error(monkeypatch):
    retry_client = OpenRouterClient(
        model="test-model",
        api_key="test-key",
        max_retries=1,
        retry_delay=0.0,
    )
    success_response = mock_response({
        "choices": [{"message": {"content": "Recovered answer"}}]
    })
    post = MagicMock(side_effect=[requests.ConnectionError(), success_response])
    monkeypatch.setattr("rag.generator.requests.post", post)

    result = retry_client.generate("System", "User")

    assert result == "Recovered answer"
    assert post.call_count == 2


def test_invalid_json_response(client, monkeypatch):
    response = MagicMock()
    response.status_code = 200
    response.json.side_effect = ValueError("Invalid JSON")
    response.raise_for_status.return_value = None

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        client.generate("System", "User")


def test_missing_choices(client, monkeypatch):
    response = mock_response({"choices": []})

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="choices"):
        client.generate("System", "User")


def test_missing_message(client, monkeypatch):
    response = mock_response({"choices": [{}]})

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="message"):
        client.generate("System", "User")


def test_empty_generated_content(client, monkeypatch):
    response = mock_response({
        "choices": [{"message": {"content": "   "}}]
    })

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    with pytest.raises(RuntimeError, match="generated content"):
        client.generate("System", "User")


def test_think_block_is_removed(client, monkeypatch):
    response = mock_response({
        "choices": [
            {
                "message": {
                    "content": "<think>Internal reasoning</think>Final answer"
                }
            }
        ]
    })

    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(return_value=response)
    )

    result = client.generate("System", "User")

    assert result == "Final answer"


def test_timeout_error(client, monkeypatch):
    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(side_effect=requests.Timeout())
    )

    with pytest.raises(RuntimeError, match="timed out"):
        client.generate("System", "User")


def test_connection_error(client, monkeypatch):
    monkeypatch.setattr(
        "rag.generator.requests.post",
        MagicMock(side_effect=requests.ConnectionError())
    )

    with pytest.raises(RuntimeError, match="request failed"):
        client.generate("System", "User")


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterClient(model="test-model", api_key="")


def test_invalid_temperature():
    with pytest.raises(ValueError):
        OpenRouterClient(
            model="test-model",
            api_key="test-key",
            temperature=3.0
        )


def test_invalid_timeout():
    with pytest.raises(ValueError):
        OpenRouterClient(
            model="test-model",
            api_key="test-key",
            timeout=0
        )