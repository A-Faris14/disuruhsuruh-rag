"""Exception hierarchy for the RAG pipeline."""

import re
from typing import Optional


def sanitize_sensitive_text(text: str) -> str:
    """Mask potential API keys or secrets in error messages."""
    if not text:
        return ""
    sanitized = re.sub(r"(sk-[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", text)
    sanitized = re.sub(r"(AIza[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", sanitized)
    sanitized = re.sub(r"(gsk_[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", sanitized)
    return sanitized


class RAGError(Exception):
    """Base exception for all RAG pipeline operations."""

    def __init__(self, message: str, original_error: Optional[Exception] = None):
        clean_message = sanitize_sensitive_text(message)
        super().__init__(clean_message)
        self.original_error = original_error


class RAGInvalidQueryError(RAGError):
    """Raised when the user query is invalid, empty, or whitespace-only."""
    pass


class RAGRetrievalError(RAGError):
    """Raised when the retrieval engine encounters an operational failure."""
    pass


class RAGPromptError(RAGError):
    """Raised when prompt construction fails."""
    pass


class RAGGenerationError(RAGError):
    """Raised when LLM response generation fails."""
    pass


class RAGUnavailableError(RAGGenerationError):
    """Raised when the underlying LLM service is temporarily unavailable or overloaded (HTTP 503)."""
    pass


class RAGEmptyResponseError(RAGError):
    """Raised when the generated LLM response is empty or missing."""
    pass
