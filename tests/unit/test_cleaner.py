
import pytest

from ingestion.cleaner import TextCleaner, clean_pages


@pytest.fixture
def cleaner():
    return TextCleaner()


def test_empty_text(cleaner):
    assert cleaner.clean("") == ""
    assert cleaner.clean(None) == ""


def test_normalize_persian_characters(cleaner):
    result = cleaner.clean("ي ك ى ة ۀ")

    assert result == "ی ک ی ه ه"


def test_normalize_spaces(cleaner):
    result = cleaner.clean("Hello    World")

    assert result == "Hello World"


def test_remove_control_characters(cleaner):
    result = cleaner.clean("Hello\x00World")

    assert result == "HelloWorld"


def test_preserve_newlines(cleaner):
    result = cleaner.clean("First line\nSecond line")

    assert result == "First line Second line"


def test_merge_hyphenated_words(cleaner):
    result = cleaner.clean("inter-\nnational")

    assert result == "international"


def test_preserve_markdown_headings(cleaner):
    text = "# Heading\nSome content"

    result = cleaner.clean(text)

    assert result == "# Heading\nSome content"


def test_preserve_code_blocks(cleaner):
    text = "```python\nx = 10\ny = 20\n```"

    result = cleaner.clean(text)

    assert "x = 10\ny = 20" in result


def test_clean_pages_preserves_metadata():
    pages = [
        {
            "content": "  Hello    World  ",
            "metadata": {
                "filename": "test.md",
                "pdf_page": 1,
                "book_page": 10
            }
        }
    ]

    result = clean_pages(pages)

    assert result[0]["content"] == "Hello World"
    assert result[0]["metadata"] == pages[0]["metadata"]


def test_clean_pages_does_not_modify_original_metadata():
    pages = [
        {
            "content": "Text",
            "metadata": {"filename": "test.md"}
        }
    ]

    result = clean_pages(pages)
    result[0]["metadata"]["new_key"] = "value"

    assert "new_key" not in pages[0]["metadata"]
