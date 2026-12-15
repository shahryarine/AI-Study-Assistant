import os
import sys
import types
from typing import List, Optional

# Restrict OpenMP/MKL thread pools and TorchDynamo before importing torch
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch
from dotenv import load_dotenv

load_dotenv()

# Kept at module scope so unit tests can monkeypatch `rag.embedder.SentenceTransformer`
SentenceTransformer = None


def _disable_torch_dynamo_import() -> None:
    """Stub torch._dynamo so transformers does not import torch._inductor on CPU."""
    if "torch._dynamo" in sys.modules:
        return

    dynamo_stub = types.ModuleType("torch._dynamo")
    dynamo_stub.assume_constant_result = lambda fn: fn
    dynamo_stub.disable = (
        lambda fn=None, *args, **kwargs: fn if callable(fn) else (lambda f: f)
    )
    dynamo_stub.is_compiling = lambda: False
    dynamo_stub.config = types.SimpleNamespace(
        cache_size_limit=8,
        suppress_errors=True,
    )
    sys.modules["torch._dynamo"] = dynamo_stub
    setattr(torch, "_dynamo", dynamo_stub)


class Embedder:
    """
    Memory-efficient wrapper around SentenceTransformer embedding models.
    Automatically selects the best available hardware device (CUDA, MPS, or CPU)
    and loads weights with low CPU memory overhead.
    """

    # Lightweight multilingual model (~470 MB) supporting both Persian and English
    DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the embedding model from an explicit argument, environment variable,
        or the lightweight multilingual default.
        """
        global SentenceTransformer

        torch.set_num_threads(1)

        if SentenceTransformer is None:
            _disable_torch_dynamo_import()
            from sentence_transformers import (
                SentenceTransformer as _SentenceTransformer,
            )

            SentenceTransformer = _SentenceTransformer

        resolved_model = (
            model_name
            or os.getenv("EMBEDDING_MODEL", "").strip()
            or self.DEFAULT_MODEL
        )
        self.model_name = resolved_model
        self.device = self._detect_device()

        # Load strictly from local cache when HF_HUB_OFFLINE is enabled
        local_files_only = os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            local_files_only=local_files_only,
            model_kwargs={"low_cpu_mem_usage": True},
        )

    def _detect_device(self) -> str:
        """Detect the optimal compute device available on the host machine."""
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def embed_text(self, text: str) -> List[float]:
        """Generate a normalized dense vector embedding for a single query string."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or solely whitespace.")

        embedding = self.model.encode(
            text.strip(),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate normalized dense vector embeddings for a batch of text chunks."""
        if not texts:
            return []

        valid_texts = [text.strip() for text in texts if text and text.strip()]
        if not valid_texts:
            raise ValueError("The provided list contains no valid text to embed.")

        embeddings = self.model.encode(
            valid_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()