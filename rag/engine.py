import logging
from typing import Optional, Dict, Any

from rag.embedder import Embedder
from rag.retriever import Retriever
from rag.context import ContextBuilder
from rag.prompts import PromptBuilder
from rag.generator import OpenRouterClient
from rag.utils import track_time

logger = logging.getLogger(__name__)


class AnswerEngine:
    """
    Orchestrates retrieval, context assembly, prompt construction, and LLM generation.
    """

    def __init__(
        self,
        retriever: Retriever,
        llm_client: OpenRouterClient,
        embedder: Optional[Embedder] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        context_builder: Optional[ContextBuilder] = None,
    ):
        self.embedder = embedder
        self.retriever = retriever
        self.llm_client = llm_client
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.context_builder = context_builder or ContextBuilder()

    def ask_question(
        self,
        question: str,
        where: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> str:
        logger.info("Processing user question...")

        with track_time("Retrieving relevant knowledge chunks", logger):
            retrieved_chunks = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                where=where,
            )
            context_text = self.context_builder.build(retrieved_chunks)

        if not context_text:
            return "No relevant information found in your documents to answer this question."

        with track_time("Formatting prompts", logger):
            prompts = self.prompt_builder.build(
                question=question,
                context=context_text,
            )

        with track_time("Generating answer via OpenRouter API", logger):
            try:
                return self.llm_client.generate(
                    system_prompt=prompts["system"],
                    user_prompt=prompts["user"],
                    is_json_mode=False,
                )
            except Exception as error:
                raise RuntimeError(f"API Generation Error: {str(error)}") from error