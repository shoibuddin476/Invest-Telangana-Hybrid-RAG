"""STEP 3 - Basic Streamlit application."""
import logging

import streamlit as st

from rag.config import SETTINGS
from rag.exceptions import RAGError
from rag.ingestion import run_ingestion
from rag.rag_chain import RAGAssistant
from rag.retrieval import build_hybrid_retriever

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="Invest Telangana RAG Assistant", page_icon="📊")
st.title("📊 Hybrid RAG Assistant")
st.caption("Ask questions about the Invest Telangana Global Summit 2026 report.")


@st.cache_resource(show_spinner="Loading retriever...")
def get_assistant() -> RAGAssistant:
    return RAGAssistant(build_hybrid_retriever())


with st.sidebar:
    st.header("Setup")
    if st.button("Build / Rebuild index"):
        try:
            with st.spinner("Ingesting PDF..."):
                n = run_ingestion()
            get_assistant.clear()
            st.success(f"Indexed {n} chunks.")
        except (RAGError, EnvironmentError) as exc:
            st.error(str(exc))
    st.write(f"Chunk size: {SETTINGS.chunk_size} | Overlap: {SETTINGS.chunk_overlap}")
    st.write(f"Hybrid weights - BM25: {SETTINGS.bm25_weight}, Vector: {SETTINGS.vector_weight}")

question = st.text_input("Your question", max_chars=SETTINGS.max_question_length)

if st.button("Ask") and question:
    try:
        with st.spinner("Thinking..."):
            result = get_assistant().ask(question)
        st.subheader("Answer")
        st.write(result["answer"])
        if result["sources"]:
            with st.expander("Sources"):
                for doc in result["sources"]:
                    st.markdown(f"**Page {doc.metadata.get('page', '?')}**")
                    st.write(doc.page_content[:400] + "...")
    except (RAGError, EnvironmentError) as exc:
        st.error(str(exc))
    except Exception:
        logging.exception("Unexpected error")
        st.error("Something went wrong. Please try again.")
