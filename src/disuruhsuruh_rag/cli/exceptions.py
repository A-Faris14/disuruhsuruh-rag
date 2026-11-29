"""Exception definitions for the Disuruhsuruh RAG CLI."""


class CLIError(Exception):
    """Base exception for CLI operations."""
    pass


class CollectionNotIndexedError(CLIError):
    """Raised when the vector store collection does not exist or has zero records."""
    pass
