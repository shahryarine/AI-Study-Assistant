
from rag.retriever import Retriever
from rag.engine import AnswerEngine
from rag.context import ContextBuilder
from rag.prompts import PromptBuilder


def test_complete_rag_question_answer_flow(
    tmp_path,
    pipeline,
    fake_embedder,
    fake_llm,
    vector_store,
):
    # Step 1: Create and ingest a document.
    file_path = tmp_path / "study_notes.md"

    file_path.write_text(
        """
--- [PDF Page 1 | Book Page 15] ---

Python is a high-level programming language.
Python supports multiple programming paradigms.
It is widely used in software development and data science.
""",
        encoding="utf-8",
    )

    indexed_count = pipeline.process_file(str(file_path))

    assert indexed_count > 0

    # Step 2: Initialize Retriever.
    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    # Step 3: Initialize AnswerEngine.
    engine = AnswerEngine(
        retriever=retriever,
        llm_client=fake_llm,
        embedder=fake_embedder,
        prompt_builder=PromptBuilder(),
        context_builder=ContextBuilder(max_chunks=3),
    )

    # Step 4: Ask a question.
    answer = engine.ask_question(
        "What is Python?",
        where={"filename": "study_notes.md"},
    )

    # Step 5: Validate the generated answer.
    assert answer == (
        "This is a test answer based on the provided context."
    )

    # LLM must have been called.
    assert len(fake_llm.calls) == 1

    # Context must reach the prompt.
    user_prompt = fake_llm.calls[0]["user_prompt"]

    assert "Python" in user_prompt
    assert "study_notes.md" in user_prompt
    assert "PDF Page: 1" in user_prompt


def test_rag_does_not_call_llm_without_context(
    fake_embedder,
    fake_llm,
    vector_store,
):
    retriever = Retriever(
        embedder=fake_embedder,
        vector_store=vector_store,
    )

    engine = AnswerEngine(
        retriever=retriever,
        llm_client=fake_llm,
        embedder=fake_embedder,
    )

    answer = engine.ask_question(
        "What is Python?"
    )

    assert answer == (
        "No relevant information found in your documents "
        "to answer this question."
    )

    # LLM should not be called when no context exists.
    assert len(fake_llm.calls) == 0
