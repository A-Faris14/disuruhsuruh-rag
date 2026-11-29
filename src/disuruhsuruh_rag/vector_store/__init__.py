"""Vector store subsystem exports."""

from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store.collection import (
    COSINE_DISTANCE_METRIC,
    MAX_COLLECTION_NAME_LENGTH,
    MIN_COLLECTION_NAME_LENGTH,
    generate_collection_name,
    generate_temporary_collection_name,
    validate_collection_compatibility,
)
from disuruhsuruh_rag.vector_store.models import (
    CollectionConfigurationError,
    CollectionInfo,
    VectorDimensionMismatchError,
    VectorStoreError,
    VectorStoreInsertionError,
)

__all__ = [
    "ChromaVectorStore",
    "COSINE_DISTANCE_METRIC",
    "MAX_COLLECTION_NAME_LENGTH",
    "MIN_COLLECTION_NAME_LENGTH",
    "generate_collection_name",
    "generate_temporary_collection_name",
    "validate_collection_compatibility",
    "CollectionConfigurationError",
    "CollectionInfo",
    "VectorDimensionMismatchError",
    "VectorStoreError",
    "VectorStoreInsertionError",
]
