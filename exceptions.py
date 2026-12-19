"""Custom exceptions for clearer error handling."""


class RAGError(Exception):
    """Base class for all application errors."""


class IngestionError(RAGError):
    """Raised when loading, chunking or indexing documents fails."""


class RetrievalError(RAGError):
    """Raised when the retriever cannot be built or queried."""


class InvalidQueryError(RAGError):
    """Raised when user input fails validation."""
