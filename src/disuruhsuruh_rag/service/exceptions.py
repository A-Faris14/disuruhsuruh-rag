"""Exception definitions for the shared RAG application service layer."""


class ServiceError(Exception):
    """Base exception for shared application service operations."""
    pass


class CollectionNotIndexedError(ServiceError):
    """Raised when the vector store collection does not exist or has zero records."""
    pass
