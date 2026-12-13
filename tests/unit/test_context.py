
import pytest

from rag.context import ContextBuilder


@pytest.fixture
def builder():
    return ContextBuilder(max_chunks=2)


def sample_chunks():
    return [
        {
            "text": "First document content",
            "metadata": {
                "filename": "a.md",
                "pdf_page": 1,
                "book_page": 10,
                "chunk_index": 0
            },
            "distance": 0.1
        },
        {
            "text": "Second document content",
            "metadata": {
                "filename": "b.md",
                "pdf_page": 2,
                "book_page": 20,
                "chunk_index": 1
            },
            "distance": 0.2
        }
    ]


def test_empty_chunks_return_empty_string(builder):
    assert builder.build([]) == ""


def test_build_context_contains_text(builder):
    result = builder.build(sample_chunks())

    assert "First document content" in result
    assert "Second document content" in result


def test_build_context_contains_metadata(builder):
    result = builder.build(sample_chunks())

    assert "a.md" in result
    assert "PDF Page: 1" in result
    assert "Book Page: 10" in result


def test_max_chunks_limit():
    builder = ContextBuilder(max_chunks=1)

    result = builder.build(sample_chunks())

    assert "First document content" in result
    assert "Second document content" not in result


def test_max_distance_filter():
    builder = ContextBuilder(max_distance=0.15)

    result = builder.build(sample_chunks())

    assert "First document content" in result
    assert "Second document content" not in result


def test_max_characters_limit():
    builder = ContextBuilder(max_characters=10)

    result = builder.build(sample_chunks())

    assert result == ""


def test_invalid_max_chunks():
    with pytest.raises(ValueError):
        ContextBuilder(max_chunks=0)


def test_invalid_max_characters():
    with pytest.raises(ValueError):
        ContextBuilder(max_characters=0)


def test_negative_max_distance():
    with pytest.raises(ValueError):
        ContextBuilder(max_distance=-0.1)
