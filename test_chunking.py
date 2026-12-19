"""Tests for fixed chunking (no API key needed)."""
from langchain_core.documents import Document

from rag.config import SETTINGS
from rag.ingestion import fixed_chunking


def test_chunks_respect_fixed_size():
    docs = [Document(page_content="x" * 2500, metadata={"page": 0})]
    chunks = fixed_chunking(docs)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= SETTINGS.chunk_size for c in chunks)


def test_chunk_ids_are_sequential():
    docs = [Document(page_content="y" * 3000, metadata={"page": 0})]
    chunks = fixed_chunking(docs)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_page_metadata_preserved():
    docs = [Document(page_content="z" * 1500, metadata={"page": 2})]
    assert all(c.metadata["page"] == 2 for c in fixed_chunking(docs))