
from unittest.mock import MagicMock

import pytest

from rag.vector_store import VectorStore


@pytest.fixture
def store(monkeypatch, tmp_path):
    fake_collection = MagicMock()
    fake_client = MagicMock()

    fake_client.get_or_create_collection.return_value = fake_collection

    fake_chroma = MagicMock()
    fake_chroma.PersistentClient.return_value = fake_client

    monkeypatch.setattr("rag.vector_store.chromadb", fake_chroma)

    vector_store = VectorStore(
        persist_directory=str(tmp_path),
        collection_name="test_collection"
    )

    return vector_store, fake_collection


def test_collection_initialization(store):
    vector_store, collection = store

    assert vector_store.collection_name == "test_collection"
    assert vector_store.collection is collection


def test_document_exists(store):
    vector_store, collection = store

    collection.get.return_value = {"ids": ["chunk-1"]}

    assert vector_store.document_exists("notes.md") is True


def test_document_does_not_exist(store):
    vector_store, collection = store

    collection.get.return_value = {"ids": []}

    assert vector_store.document_exists("notes.md") is False


def test_document_exists_with_empty_filename(store):
    vector_store, collection = store

    assert vector_store.document_exists("") is False
    collection.get.assert_not_called()


def test_delete_document(store):
    vector_store, collection = store

    collection.get.return_value = {
        "ids": ["chunk-1", "chunk-2"]
    }

    result = vector_store.delete_document("notes.md")

    assert result == 2
    collection.delete.assert_called_once_with(
        ids=["chunk-1", "chunk-2"]
    )


def test_delete_nonexistent_document(store):
    vector_store, collection = store

    collection.get.return_value = {"ids": []}

    assert vector_store.delete_document("notes.md") == 0
    collection.delete.assert_not_called()


def test_add_documents(store):
    vector_store, collection = store

    documents = [
        {
            "chunk_id": "id-1",
            "content": "First chunk",
            "metadata": {"filename": "notes.md"}
        }
    ]

    embeddings = [[0.1, 0.2, 0.3]]

    vector_store.add_documents(documents, embeddings)

    collection.upsert.assert_called_once_with(
        ids=["id-1"],
        documents=["First chunk"],
        embeddings=embeddings,
        metadatas=[{"filename": "notes.md"}]
    )


def test_add_documents_with_empty_list(store):
    vector_store, collection = store

    vector_store.add_documents([], [])

    collection.upsert.assert_not_called()


def test_add_documents_dimension_mismatch(store):
    vector_store, _ = store

    documents = [{"chunk_id": "id-1", "content": "Text"}]

    with pytest.raises(ValueError):
        vector_store.add_documents(documents, [])


def test_add_documents_without_chunk_id(store):
    vector_store, _ = store

    documents = [{"content": "Text"}]

    with pytest.raises(ValueError):
        vector_store.add_documents(documents, [[0.1, 0.2]])


def test_search(store):
    vector_store, collection = store

    collection.count.return_value = 10
    collection.query.return_value = {"documents": [["Text"]]}

    result = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=5
    )

    assert result == {"documents": [["Text"]]}

    collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=5
    )


def test_search_with_metadata_filter(store):
    vector_store, collection = store

    collection.count.return_value = 10
    collection.query.return_value = {}

    vector_store.search(
        query_embedding=[0.1, 0.2],
        top_k=3,
        where={"filename": "notes.md"}
    )

    collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2]],
        n_results=3,
        where={"filename": "notes.md"}
    )


def test_search_limits_top_k_to_document_count(store):
    vector_store, collection = store

    collection.count.return_value = 2
    collection.query.return_value = {}

    vector_store.search([0.1, 0.2], top_k=5)

    assert collection.query.call_args.kwargs["n_results"] == 2


def test_search_empty_collection(store):
    vector_store, collection = store

    collection.count.return_value = 0

    result = vector_store.search([0.1, 0.2])

    assert result == {
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }

    collection.query.assert_not_called()


def test_search_invalid_top_k(store):
    vector_store, _ = store

    with pytest.raises(ValueError):
        vector_store.search([0.1, 0.2], top_k=0)


def test_count(store):
    vector_store, collection = store

    collection.count.return_value = 7

    assert vector_store.count() == 7
