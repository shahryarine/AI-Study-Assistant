import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from rag.embedder import Embedder
from rag.vector_store import VectorStore

load_dotenv()


class Retriever:
    """
    Coordinates semantic search by converting user queries into vector representations
    and retrieving the most relevant chunks from the VectorStore.
    """

    DEFAULT_TOP_K = 5

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        default_top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ):
        self.embedder = embedder or Embedder()
        self.vector_store = vector_store or VectorStore()

        env_top_k = os.getenv("TOP_K", "").strip()
        self.default_top_k = (
            default_top_k
            if default_top_k is not None
            else (int(env_top_k) if env_top_k else self.DEFAULT_TOP_K)
        )

        env_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else (float(env_threshold) if env_threshold else None)
        )

        if self.default_top_k <= 0:
            raise ValueError("default_top_k must be strictly positive.")

        if self.similarity_threshold is not None and not (
            0.0 <= self.similarity_threshold <= 1.0
        ):
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant knowledge chunks filtered by metadata
        and minimum cosine similarity threshold.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty.")

        effective_top_k = top_k if top_k is not None else self.default_top_k
        if effective_top_k <= 0:
            raise ValueError("top_k threshold must be strictly positive.")

        effective_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        if self.vector_store.count() == 0:
            return []

        query_embedding = self.embedder.embed_text(query)
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=effective_top_k,
            where=where,
        )

        documents = (
            results.get("documents", [[]])[0] if results.get("documents") else []
        )
        metadatas = (
            results.get("metadatas", [[]])[0] if results.get("metadatas") else []
        )
        distances = (
            results.get("distances", [[]])[0] if results.get("distances") else []
        )

        retrieved_chunks: List[Dict[str, Any]] = []

        for document, metadata, distance in zip(documents, metadatas, distances):
            # ChromaDB cosine space returns cosine distance in [0, 2]; similarity = 1 - distance
            similarity = 1.0 - float(distance)
            if (
                effective_threshold is not None
                and similarity < effective_threshold
            ):
                continue

            retrieved_chunks.append(
                {
                    "text": document,
                    "metadata": metadata or {},
                    "distance": float(distance),
                    "similarity": round(similarity, 4),
                }
            )

        return retrieved_chunks