
import pytest

from rag.chunker import TextChunker


@pytest.fixture
def chunker():
    return TextChunker(chunk_size=100, chunk_overlap=20)


def test_empty_text_returns_empty_list(chunker):
    assert chunker.split_text("") == []
    assert chunker.split_text("   ") == []


def test_split_text_returns_chunks(chunker):
    text = "This is a sample sentence. " * 20

    chunks = chunker.split_text(text)

    assert len(chunks) > 1
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)


def test_chunks_respect_size_limit(chunker):
    text = "word " * 100

    chunks = chunker.split_text(text)

    assert all(len(chunk) <= 100 for chunk in chunks)


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0, chunk_overlap=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)


def test_negative_overlap():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=-1)


def test_chunk_id_is_deterministic(chunker):
    first = chunker._generate_chunk_id(
        text="Sample",
        source_identifier="file.md",
        pdf_page=1,
        book_page=10,
        chunk_index=0
    )

    second = chunker._generate_chunk_id(
        text="Sample",
        source_identifier="file.md",
        pdf_page=1,
        book_page=10,
        chunk_index=0
    )

    assert first == second


def test_chunk_id_changes_with_page(chunker):
    first = chunker._generate_chunk_id(
        "Sample", "file.md", pdf_page=1
    )

    second = chunker._generate_chunk_id(
        "Sample", "file.md", pdf_page=2
    )

    assert first != second


def test_chunk_pages_preserves_metadata(chunker):
    pages = [
        {
            "content": "This is a sample document. " * 10,
            "metadata": {
                "filename": "test.md",
                "pdf_page": 1,
                "book_page": 10
            }
        }
    ]

    chunks = list(chunker.chunk_pages(pages))

    assert len(chunks) > 0

    for chunk in chunks:
        assert "chunk_id" in chunk
        assert "content" in chunk
        assert "metadata" in chunk

        assert chunk["metadata"]["filename"] == "test.md"
        assert chunk["metadata"]["pdf_page"] == 1
        assert chunk["metadata"]["book_page"] == 10
        assert chunk["metadata"]["chunk_size"] == len(chunk["content"])


def test_chunk_pages_skips_empty_pages(chunker):
    pages = [
        {"content": "", "metadata": {"filename": "empty.md"}},
        {"content": "   ", "metadata": {"filename": "empty.md"}}
    ]

    assert list(chunker.chunk_pages(pages)) == []
