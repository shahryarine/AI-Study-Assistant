
import pytest

from ingestion.loader import MarkdownLoader


def test_load_markdown_file(tmp_path):
    file = tmp_path / "sample.md"
    file.write_text("# Title\nSome content", encoding="utf-8")

    loader = MarkdownLoader(str(file))
    result = loader.load()

    assert len(result) == 1
    assert result[0]["content"] == "# Title\nSome content"
    assert result[0]["metadata"]["filename"] == "sample.md"


def test_load_txt_file(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Simple text content", encoding="utf-8")

    result = MarkdownLoader(str(file)).load()

    assert result[0]["content"] == "Simple text content"


def test_load_file_with_page_markers(tmp_path):
    content = (
        "Introduction\n"
        "--- [PDF Page 1 | Book Page 10] ---\n"
        "First page content\n"
        "--- [PDF Page 2 | Book Page 11] ---\n"
        "Second page content"
    )

    file = tmp_path / "book.md"
    file.write_text(content, encoding="utf-8")

    result = MarkdownLoader(str(file)).load()

    assert len(result) == 3

    assert result[0]["metadata"]["pdf_page"] == 0
    assert result[0]["content"] == "Introduction"

    assert result[1]["metadata"]["pdf_page"] == 1
    assert result[1]["metadata"]["book_page"] == 10

    assert result[2]["metadata"]["pdf_page"] == 2
    assert result[2]["metadata"]["book_page"] == 11


def test_file_not_found():
    loader = MarkdownLoader("nonexistent.md")

    with pytest.raises(FileNotFoundError):
        loader.load()


def test_invalid_file_extension(tmp_path):
    file = tmp_path / "sample.pdf"
    file.write_text("content", encoding="utf-8")

    loader = MarkdownLoader(str(file))

    with pytest.raises(ValueError):
        loader.load()


def test_empty_file(tmp_path):
    file = tmp_path / "empty.md"
    file.write_text("   ", encoding="utf-8")

    loader = MarkdownLoader(str(file))

    with pytest.raises(ValueError):
        loader.load()


def test_path_is_directory(tmp_path):
    loader = MarkdownLoader(str(tmp_path))

    with pytest.raises(ValueError):
        loader.load()
