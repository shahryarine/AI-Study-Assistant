
from unittest.mock import MagicMock

import pytest

from rag.engine import AnswerEngine


@pytest.fixture
def dependencies():
    retriever = MagicMock()
    llm_client = MagicMock()
    prompt_builder = MagicMock()
    context_builder = MagicMock()

    return retriever, llm_client, prompt_builder, context_builder


@pytest.fixture
def engine(dependencies):
    retriever, llm_client, prompt_builder, context_builder = dependencies

    return AnswerEngine(
        retriever=retriever,
        llm_client=llm_client,
        prompt_builder=prompt_builder,
        context_builder=context_builder
    )


def test_no_context_returns_default_message(engine, dependencies):
    retriever, llm_client, _, context_builder = dependencies

    retriever.retrieve.return_value = []
    context_builder.build.return_value = ""

    result = engine.ask_question("What is AI?")

    assert result == (
        "No relevant information found in your documents to answer this question."
    )

    llm_client.generate.assert_not_called()


def test_successful_answer(engine, dependencies):
    retriever, llm_client, prompt_builder, context_builder = dependencies

    retriever.retrieve.return_value = [{"text": "AI context"}]
    context_builder.build.return_value = "AI context"

    prompt_builder.build.return_value = {
        "system": "System prompt",
        "user": "User prompt"
    }

    llm_client.generate.return_value = "AI is artificial intelligence."

    result = engine.ask_question("What is AI?")

    assert result == "AI is artificial intelligence."

    retriever.retrieve.assert_called_once()
    prompt_builder.build.assert_called_once()
    llm_client.generate.assert_called_once_with(
        system_prompt="System prompt",
        user_prompt="User prompt",
        is_json_mode=False
    )


def test_where_filter_is_forwarded(engine, dependencies):
    retriever, _, _, context_builder = dependencies

    retriever.retrieve.return_value = []
    context_builder.build.return_value = ""

    engine.ask_question(
        "Question",
        where={"filename": "notes.md"}
    )

    assert retriever.retrieve.call_args.kwargs["where"] == {
        "filename": "notes.md"
    }


def test_top_k_is_forwarded(engine, dependencies):
    retriever, _, _, context_builder = dependencies

    retriever.retrieve.return_value = []
    context_builder.build.return_value = ""

    engine.ask_question("Question", top_k=3)

    assert retriever.retrieve.call_args.kwargs["top_k"] == 3


def test_generation_error_is_wrapped(engine, dependencies):
    retriever, llm_client, prompt_builder, context_builder = dependencies

    retriever.retrieve.return_value = [{"text": "Context"}]
    context_builder.build.return_value = "Context"

    prompt_builder.build.return_value = {
        "system": "System",
        "user": "User"
    }

    llm_client.generate.side_effect = ValueError("API failed")

    with pytest.raises(RuntimeError, match="API Generation Error"):
        engine.ask_question("Question")
