
from unittest.mock import MagicMock

import pytest

import rag.pipeline as pipeline_module
from rag.pipeline import Pipeline


@pytest.fixture
def pipeline(monkeypatch):
    chunker = MagicMock()
    embedder = MagicMock()
    vector_store = MagicMock()

    vector_store.document_exists.return_value = False

    pipeline = Pipeline(
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store
    )

    monkeypatch.setattr(
        pipeline_module,
        "MarkdownLoader",
        MagicMock(return_value=MagicMock(
            load=MagicMock(return_value=[
                {
                    "content": "Sample text",
                    "metadata": {"filename": "sample.md"}
                }
            ])
        ))
    )

    monkeypatch.setattr(
        pipeline_module,
        "clean_pages",
        lambda pages: pages
    )

    return pipeline, chunker, embedder, vector_store


def test_process_file(pipeline, tmp_path):
    pipeline, chunker, embedder, vector_store = pipeline

    file = tmp_path / "sample.md"
    file.write_text("Sample text", encoding="utf-8")

    chunker.chunk_pages.return_value = iter([
        {
            "chunk_id": "id-1",
            "content": "First chunk",
            "metadata": {"filename": "sample.md"}
        },
        {
            "chunk_id": "id-2",
            "content": "Second chunk",
            "metadata": {"filename": "sample.md"}
        }
    ])

    embedder.embed_texts.return_value = [
        [0.1, 0.2],
        [0.3, 0.4]
    ]

    result = pipeline.process_file(str(file))

    assert result == 2
    embedder.embed_texts.assert_called_once()
    vector_store.add_documents.assert_called_once()


def test_process_file_batches(pipeline, tmp_path):
    pipeline, chunker, embedder, vector_store = pipeline

    file = tmp_path / "sample.md"
    file.write_text("Sample text", encoding="utf-8")

    chunker.chunk_pages.return_value = iter([
        {"chunk_id": f"id-{i}", "content": f"text-{i}", "metadata": {}}
        for i in range(5)
    ])

    embedder.embed_texts.side_effect = lambda texts: [
        [0.1, 0.2] for _ in texts
    ]

    result = pipeline.process_file(str(file), batch_size=2)

    assert result == 5
    assert embedder.embed_texts.call_count == 3
    assert vector_store.add_documents.call_count == 3


def test_overwrite_deletes_existing_document(pipeline, tmp_path):
    pipeline, chunker, embedder, vector_store = pipeline

    file = tmp_path / "sample.md"
    file.write_text("Sample text", encoding="utf-8")

    vector_store.document_exists.return_value = True
    chunker.chunk_pages.return_value = iter([])

    result = pipeline.process_file(
        str(file),
        overwrite=True
    )

    assert result == 0
    vector_store.delete_document.assert_called_once_with("sample.md")


def test_overwrite_false_does_not_delete(pipeline, tmp_path):
    pipeline, chunker, embedder, vector_store = pipeline

    file = tmp_path / "sample.md"
    file.write_text("Sample text", encoding="utf-8")

    vector_store.document_exists.return_value = True
    chunker.chunk_pages.return_value = iter([])

    pipeline.process_file(
        str(file),
        overwrite=False
    )

    vector_store.delete_document.assert_not_called()


def test_empty_chunks_return_zero(pipeline, tmp_path):
    pipeline, chunker, embedder, vector_store = pipeline

    file = tmp_path / "sample.md"
    file.write_text("Sample text", encoding="utf-8")

    chunker.chunk_pages.return_value = iter([])

    result = pipeline.process_file(str(file))

    assert result == 0
    embedder.embed_texts.assert_not_called()
    vector_store.add_documents.assert_not_called()
