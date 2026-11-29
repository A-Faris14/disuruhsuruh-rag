"""Exception definitions for the Disuruhsuruh RAG CLI."""

from disuruhsuruh_rag.service.exceptions import CollectionNotIndexedError


class CLIError(Exception):
    """Base exception for CLI operations."""
    pass


__all__ = [
    "CLIError",
    "CollectionNotIndexedError",
]
