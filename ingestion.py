"""STEP 1 - Data ingestion pipeline: load PDF -> fixed chunking -> embed -> store."""
import json
import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

from rag.config import SETTINGS, get_api_key
from rag.exceptions import IngestionError

logger = logging.getLogger(__name__)

CHUNKS_FILE = "chunks.json"


def load_pdf(pdf_path: Path) -> List[Document]:
    """Load a PDF into LangChain Documents (one per page)."""
    if not pdf_path.is_file():
        raise IngestionError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise IngestionError("Only .pdf files are supported.")
    try:
        docs = PyPDFLoader(str(pdf_path)).load()
    except Exception as exc:
        raise IngestionError(f"Failed to read PDF: {exc}") from exc
    if not docs:
        raise IngestionError("The PDF contains no extractable text.")
    logger.info("Loaded %d pages", len(docs))
    return docs


def fixed_chunking(docs: List[Document]) -> List[Document]:
    """Split documents into FIXED-size chunks (separator='' => pure character windows)."""
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=SETTINGS.chunk_size,
        chunk_overlap=SETTINGS.chunk_overlap,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    logger.info("Created %d fixed-size chunks", len(chunks))
    return chunks


def save_chunks(chunks: List[Document], index_dir: Path) -> None:
    """Save chunks as JSON (safer than pickle, which can execute code on load)."""
    payload = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
    (index_dir / CHUNKS_FILE).write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def load_chunks(index_dir: Path) -> List[Document]:
    path = index_dir / CHUNKS_FILE
    if not path.is_file():
        raise IngestionError("Index not found. Run the ingestion step first.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in data]
    except (ValueError, KeyError) as exc:
        raise IngestionError(f"Corrupted chunks file: {exc}") from exc


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=SETTINGS.embedding_model, google_api_key=get_api_key()
    )


def load_vector_store() -> FAISS:
    """Load the FAISS index saved by this project (trusted local file)."""
    if not (SETTINGS.index_dir / "index.faiss").is_file():
        raise IngestionError("Vector index not found. Run the ingestion step first.")
    return FAISS.load_local(
        str(SETTINGS.index_dir),
        get_embeddings(),
        allow_dangerous_deserialization=True,  # safe: file is created by this app only
    )


def run_ingestion(pdf_path: Path = SETTINGS.pdf_path) -> int:
    """Full pipeline. Returns the number of chunks indexed."""
    docs = load_pdf(pdf_path)
    chunks = fixed_chunking(docs)
    try:
        SETTINGS.index_dir.mkdir(parents=True, exist_ok=True)
        store = FAISS.from_documents(chunks, get_embeddings())
        store.save_local(str(SETTINGS.index_dir))
        save_chunks(chunks, SETTINGS.index_dir)
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(f"Indexing failed: {exc}") from exc
    return len(chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(f"Indexed {run_ingestion()} chunks.")
