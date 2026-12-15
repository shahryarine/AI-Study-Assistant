import logging
import os
import sys

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Ensure project root has top import priority when run via `streamlit run app/main.py`
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.ui_utils import attach_ui_logger, detach_ui_logger, handle_ui_error

st.set_page_config(page_title="AI Study Assistant", layout="centered")
logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Initializing AI Infrastructure...")
def load_core_components():
    """Instantiate and cache heavyweight RAG pipeline and engine dependencies."""
    try:
        # Load Embedder before importing chromadb/onnxruntime to minimize peak virtual memory commit
        from rag.embedder import Embedder

        embedder = Embedder()

        from rag.chunker import TextChunker
        from rag.context import ContextBuilder
        from rag.engine import AnswerEngine
        from rag.generator import OpenRouterClient
        from rag.pipeline import Pipeline
        from rag.retriever import Retriever
        from rag.vector_store import VectorStore

        vector_store = VectorStore()
        retriever = Retriever(embedder=embedder, vector_store=vector_store)
        context_builder = ContextBuilder(max_chunks=retriever.default_top_k)
        llm_client = OpenRouterClient()

        pipeline = Pipeline(
            chunker=TextChunker(),
            embedder=embedder,
            vector_store=vector_store,
        )
        engine = AnswerEngine(
            retriever=retriever,
            llm_client=llm_client,
            embedder=embedder,
            context_builder=context_builder,
        )

        return pipeline, engine, vector_store
    except Exception as error:
        st.error(f"Critical System Failure: {error}")
        logger.exception("Initialization Error")
        st.stop()


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "current_file" not in st.session_state:
        st.session_state.current_file = None


def _index_uploaded_file(pipeline, uploaded_file, overwrite: bool = True) -> None:
    """Save the uploaded file temporarily and run the ingestion pipeline."""
    file_name = uploaded_file.name
    with st.status("Processing Document...", expanded=True) as status:
        ui_handler = attach_ui_logger(status)
        try:
            os.makedirs("data/temp", exist_ok=True)
            temp_path = os.path.join("data/temp", file_name)

            with open(temp_path, "wb") as file_buffer:
                file_buffer.write(uploaded_file.getbuffer())

            chunks_indexed = pipeline.process_file(temp_path, overwrite=overwrite)
            st.session_state.current_file = file_name
            status.update(
                label=f"Indexed {chunks_indexed} chunks successfully!",
                state="complete",
                expanded=False,
            )
            st.toast("Document is ready for chat!")
        except Exception as error:
            status.update(label="Processing failed", state="error")
            handle_ui_error(error)
        finally:
            detach_ui_logger(ui_handler)


def main() -> None:
    """Render the main Streamlit interface and handle document Q&A interactions."""
    init_session_state()
    pipeline, engine, vector_store = load_core_components()

    st.title("AI Study Assistant")
    st.markdown(
        "Upload your **Markdown (.md)** or **Text (.txt)** notes to chat with your knowledge base."
    )

    uploaded_file = st.file_uploader("Upload Notes", type=["md", "txt"])

    if uploaded_file is not None:
        file_name = uploaded_file.name

        if vector_store.document_exists(file_name):
            st.session_state.current_file = file_name
            col_info, col_action = st.columns([3, 1])
            with col_info:
                st.success(f"'{file_name}' is already indexed in the database.")
            with col_action:
                if st.button("Re-index", key=f"reindex_{file_name}"):
                    _index_uploaded_file(pipeline, uploaded_file, overwrite=True)
        elif st.session_state.current_file != file_name:
            _index_uploaded_file(pipeline, uploaded_file, overwrite=True)

    search_scope = st.radio(
        "Search Scope",
        options=["Current file only", "All indexed documents"],
        horizontal=True,
        disabled=st.session_state.current_file is None,
    )

    st.divider()
    st.subheader("Chat with your Notes")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        if not prompt.strip():
            st.toast("Please enter a valid question.")
            return

        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        where_filter = None
        if search_scope == "Current file only" and st.session_state.current_file:
            where_filter = {"filename": st.session_state.current_file}

        with st.chat_message("assistant"):
            with st.status("Analyzing knowledge base...", expanded=True) as qa_status:
                ui_handler = attach_ui_logger(qa_status)
                answer = ""
                generation_failed = False
                try:
                    answer = engine.ask_question(prompt, where=where_filter)
                    qa_status.update(
                        label="Answer generated",
                        state="complete",
                        expanded=False,
                    )
                except Exception as error:
                    generation_failed = True
                    qa_status.update(label="Generation failed", state="error")
                    handle_ui_error(error)
                finally:
                    detach_ui_logger(ui_handler)

            if not generation_failed and answer:
                st.markdown(answer)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )


if __name__ == "__main__":
    try:
        main()
    except Exception as fatal_error:
        st.error(f"A fatal application error occurred: {fatal_error}")
        logger.exception("App Crash")