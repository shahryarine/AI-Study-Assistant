
import pytest

from rag.embedder import Embedder


class FakeEmbedding:
    def tolist(self):
        return [0.1, 0.2, 0.3]


class FakeModel:
    def __init__(self):
        self.last_input = None

    def encode(self, texts, **kwargs):
        self.last_input = texts

        if isinstance(texts, str):
            return FakeEmbedding()

        return FakeBatchEmbedding(len(texts))

class FakeBatchEmbedding:
    def __init__(self, count):
        self.count = count

    def tolist(self):
        return [
            [0.1, 0.2, 0.3]
            for _ in range(self.count)
        ]


@pytest.fixture
def embedder(monkeypatch):
    monkeypatch.setattr(
        "rag.embedder.SentenceTransformer",
        lambda *args, **kwargs: FakeModel()
    )

    return Embedder(model_name="fake-model")


def test_model_name(embedder):
    assert embedder.model_name == "fake-model"


def test_embed_text(embedder):
    result = embedder.embed_text("Hello world")

    assert result == [0.1, 0.2, 0.3]


def test_embed_text_strips_whitespace(embedder):
    embedder.embed_text("  Hello world  ")

    assert embedder.model.last_input == "Hello world"


def test_embed_text_empty_input(embedder):
    with pytest.raises(ValueError):
        embedder.embed_text("")


def test_embed_text_whitespace_input(embedder):
    with pytest.raises(ValueError):
        embedder.embed_text("   ")


def test_embed_texts(embedder):
    result = embedder.embed_texts(["First", "Second"])

    assert len(result) == 2
    assert result[0] == [0.1, 0.2, 0.3]


def test_embed_texts_empty_list(embedder):
    assert embedder.embed_texts([]) == []


def test_embed_texts_only_invalid_texts(embedder):
    with pytest.raises(ValueError):
        embedder.embed_texts(["", "   "])


def test_embed_texts_removes_invalid_items(embedder):
    result = embedder.embed_texts(["First", "", "Second"])

    assert len(result) == 2
    assert embedder.model.last_input == ["First", "Second"]
