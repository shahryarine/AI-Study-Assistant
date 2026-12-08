from typing import List, Dict, Any, Optional


class ContextBuilder:
    """
    Builds a structured context string from retrieved chunks while enforcing
    chunk count, character budget, and maximum distance constraints.
    """

    def __init__(
        self,
        max_chunks: int = 5,
        max_characters: int = 6000,
        max_distance: Optional[float] = None,
    ):
        if max_chunks <= 0:
            raise ValueError("max_chunks must be greater than zero.")

        if max_characters <= 0:
            raise ValueError("max_characters must be greater than zero.")

        if max_distance is not None and max_distance < 0:
            raise ValueError("max_distance cannot be negative.")

        self.max_chunks = max_chunks
        self.max_characters = max_characters
        self.max_distance = max_distance

    def build(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Convert retrieved chunks into a formatted context string.
        """
        if not retrieved_chunks:
            return ""

        selected_chunks = retrieved_chunks[: self.max_chunks]
        context_parts: List[str] = []
        current_length = 0

        for index, chunk in enumerate(selected_chunks, start=1):
            distance = chunk.get("distance")
            if (
                self.max_distance is not None
                and distance is not None
                and distance > self.max_distance
            ):
                continue

            text = chunk.get("text", "").strip()
            metadata = chunk.get("metadata", {})
            if not text:
                continue

            filename = metadata.get("filename", "Unknown")
            pdf_page = metadata.get("pdf_page", "Unknown")
            book_page = metadata.get("book_page", "Unknown")
            chunk_index = metadata.get("chunk_index", "Unknown")

            formatted_block = (
                f"[Source {index}]\n"
                f"File: {filename}\n"
                f"PDF Page: {pdf_page}\n"
                f"Book Page: {book_page}\n"
                f"Chunk: {chunk_index}\n\n"
                f"{text}"
            )

            if current_length + len(formatted_block) > self.max_characters:
                break

            context_parts.append(formatted_block)
            current_length += len(formatted_block) + 2

        return "\n\n".join(context_parts)