
from rag.retriever import Retriever


def insert_test_documents(vector_store):
    documents = [
        {
            "chunk_id": "chunk_001",
            "content": "Python is a programming language.",
            "metadata": {
                "filename": "python.md",
                "pdf_page": 1,
                "book_page": 10,
            },
        },
        {
            "chunk_id": "chunk_002",
            "content": "Python supports object oriented programming.",
            "metadata": {
                "filename": "python.md",
                "pdf_page": 2,
                "book_page": 11,
            },
        },
        {
            "chunk_id": "chunk_003",
            "content": "Java is another programming language.",
            "metadata": {
                "filename": "java.md",
                "pdf_page": 1,
                "book_page": 20,
            },
        },
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ]

    vector_store.add_documents(
        documents=documents,
        embeddings=embeddings,
    )


def test_retrieval_returns_results(
    vector_store,
    fake_embedder,
):
    insert_test_documents(vector_store)

    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    results = retriever.retrieve(
        query="What is Python?",
        top_k=2,
    )

    assert len(results) == 2

    assert "text" in results[0]
    assert "metadata" in results[0]
    assert "distance" in results[0]
    assert "similarity" in results[0]


def test_retrieval_respects_top_k(
    vector_store,
    fake_embedder,
):
    insert_test_documents(vector_store)

    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    results = retriever.retrieve(
        query="Programming language",
        top_k=1,
    )

    assert len(results) == 1


def test_retrieval_metadata_filtering(
    vector_store,
    fake_embedder,
):
    insert_test_documents(vector_store)

    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    results = retriever.retrieve(
        query="Python",
        top_k=5,
        where={"filename": "python.md"},
    )

    assert len(results) == 2

    for result in results:
        assert result["metadata"]["filename"] == "python.md"


def test_retrieval_from_empty_database(
    vector_store,
    fake_embedder,
):
    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    results = retriever.retrieve("Python")

    assert results == []

    # No embedding is necessary for an empty database.
    assert fake_embedder.single_calls == []


def test_retrieval_rejects_empty_query(
    vector_store,
    fake_embedder,
):
    import pytest

    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    with pytest.raises(ValueError):
        retriever.retrieve("")
