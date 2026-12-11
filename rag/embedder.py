import os
import torch
from typing import List, Optional
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()


class Embedder:
    """
    A memory-efficient wrapper for SentenceTransformer embedding models.
    Handles device allocation (CPU/GPU) and batch processing to prevent OOM errors.
    """

    DEFAULT_MODEL = "BAAI/bge-m3"

    def __init__(self, model_name: Optional[str] = None):
        resolved_model = (
            model_name
            or os.getenv("EMBEDDING_MODEL", "").strip()
            or self.DEFAULT_MODEL
        )
        self.model_name = resolved_model
        self.device = self._detect_device()
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def _detect_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def embed_text(self, text: str) -> List[float]:
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or solely whitespace.")

        embedding = self.model.encode(
            text.strip(),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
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