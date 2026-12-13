
from unittest.mock import MagicMock

import pytest

from rag.retriever import Retriever


@pytest.fixture
def dependencies():
    embedder = MagicMock()
    vector_store = MagicMock()

    embedder.embed_text.return_value = [0.1, 0.2, 0.3]

    return embedder, vector_store


@pytest.fixture
def retriever(dependencies):
    embedder, vector_store = dependencies

    return Retriever(
        embedder=embedder,
        vector_store=vector_store,
        default_top_k=5
    )


def test_invalid_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("")


def test_invalid_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("question", top_k=0)


def test_empty_vector_store(retriever, dependencies):
    embedder, vector_store = dependencies
    vector_store.count.return_value = 0

    result = retriever.retrieve("question")

    assert result == []
    embedder.embed_text.assert_not_called()
    vector_store.search.assert_not_called()


def test_retrieve_results(retriever, dependencies):
    embedder, vector_store = dependencies

    vector_store.count.return_value = 2
    vector_store.search.return_value = {
        "documents": [["First text", "Second text"]],
        "metadatas": [[
            {"filename": "a.md"},
            {"filename": "b.md"}
        ]],
        "distances": [[0.1, 0.2]]
    }

    result = retriever.retrieve("question")

    assert len(result) == 2
    assert result[0]["text"] == "First text"
    assert result[0]["similarity"] == 0.9
    assert result[0]["distance"] == 0.1


def test_similarity_threshold_filters_results(retriever, dependencies):
    _, vector_store = dependencies

    retriever.similarity_threshold = 0.8

    vector_store.count.return_value = 2
    vector_store.search.return_value = {
        "documents": [["Relevant", "Irrelevant"]],
        "metadatas": [[{}, {}]],
        "distances": [[0.1, 0.5]]
    }

    result = retriever.retrieve("question")

    assert len(result) == 1
    assert result[0]["text"] == "Relevant"


def test_retrieve_passes_where_filter(retriever, dependencies):
    _, vector_store = dependencies

    vector_store.count.return_value = 1
    vector_store.search.return_value = {
        "documents": [["Text"]],
        "metadatas": [[{}]],
        "distances": [[0.1]]
    }

    retriever.retrieve(
        "question",
        where={"filename": "notes.md"}
    )

    assert vector_store.search.call_args.kwargs["where"] == {
        "filename": "notes.md"
    }


def test_retrieve_uses_custom_top_k(retriever, dependencies):
    _, vector_store = dependencies

    vector_store.count.return_value = 1
    vector_store.search.return_value = {
        "documents": [["Text"]],
        "metadatas": [[{}]],
        "distances": [[0.1]]
    }

    retriever.retrieve("question", top_k=3)

    assert vector_store.search.call_args.kwargs["top_k"] == 3


def test_invalid_similarity_threshold():
    with pytest.raises(ValueError):
        Retriever(
            embedder=MagicMock(),
            vector_store=MagicMock(),
            similarity_threshold=1.5
        )


def test_similarity_threshold_override(retriever, dependencies):
    _, vector_store = dependencies

    vector_store.count.return_value = 2
    vector_store.search.return_value = {
        "documents": [["A", "B"]],
        "metadatas": [[{}, {}]],
        "distances": [[0.1, 0.5]]
    }

    result = retriever.retrieve(
        "question",
        similarity_threshold=0.4
    )

    assert len(result) == 2
