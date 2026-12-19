"""STEP 2 - Hybrid retrieval: BM25 (keyword) + FAISS (semantic) via EnsembleRetriever."""
import logging

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever

from rag.config import SETTINGS
from rag.exceptions import IngestionError, RetrievalError
from rag.ingestion import load_chunks, load_vector_store

logger = logging.getLogger(__name__)


def build_hybrid_retriever() -> BaseRetriever:
    """Combine keyword search and vector search with weighted rank fusion."""
    try:
        chunks = load_chunks(SETTINGS.index_dir)
        vector_store = load_vector_store()

        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = SETTINGS.top_k

        semantic = vector_store.as_retriever(search_kwargs={"k": SETTINGS.top_k})

        return EnsembleRetriever(
            retrievers=[bm25, semantic],
            weights=[SETTINGS.bm25_weight, SETTINGS.vector_weight],
        )
    except IngestionError:
        raise
    except Exception as exc:
        raise RetrievalError(f"Could not build hybrid retriever: {exc}") from exc
