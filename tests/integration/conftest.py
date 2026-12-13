
import pytest

from rag.embedder import Embedder
from rag.vector_store import VectorStore
from rag.chunker import TextChunker
from rag.pipeline import Pipeline


class FakeEmbedder:
    """A lightweight embedder that does not download any model."""

    def __init__(self):
        self.batch_calls = []
        self.single_calls = []

    def embed_texts(self, texts, batch_size=32):
        self.batch_calls.append(len(texts))
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_text(self, text):
        self.single_calls.append(text)
        return [1.0, 0.0, 0.0]


class FakeLLM:
    """A fake LLM that does not call OpenRouter."""

    def __init__(self):
        self.calls = []

    def generate(self, system_prompt, user_prompt, is_json_mode=False):
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "is_json_mode": is_json_mode,
        })
        return "This is a test answer based on the provided context."


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def vector_store(tmp_path):
    """Use a real ChromaDB instance in a temporary directory."""

    return VectorStore(
        persist_directory=str(tmp_path / "test_chroma"),
        collection_name="integration_test",
    )


@pytest.fixture
def chunker():
    return TextChunker(
        chunk_size=80,
        chunk_overlap=10,
    )


@pytest.fixture
def pipeline(chunker, fake_embedder, vector_store):
    return Pipeline(
        chunker=chunker,
        embedder=fake_embedder,
        vector_store=vector_store,
    )
