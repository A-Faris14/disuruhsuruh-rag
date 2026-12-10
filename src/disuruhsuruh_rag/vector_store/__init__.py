"""Vector store subsystem exports."""

from disuruhsuruh_rag.vector_store.base import BaseVectorStore
from disuruhsuruh_rag.vector_store.chroma import ChromaVectorStore
from disuruhsuruh_rag.vector_store.collection import (
    COSINE_DISTANCE_METRIC,
    MAX_COLLECTION_NAME_LENGTH,
    MIN_COLLECTION_NAME_LENGTH,
    generate_collection_name,
    generate_temporary_collection_name,
    validate_collection_compatibility,
)
from disuruhsuruh_rag.vector_store.factory import create_vector_store
from disuruhsuruh_rag.vector_store.models import (
    CollectionConfigurationError,
    CollectionInfo,
    PromotionAmbiguousError,
    PromotionNotAppliedError,
    VectorDimensionMismatchError,
    VectorSearchMatch,
    VectorStoreConfigurationError,
    VectorStoreError,
    VectorStoreInsertionError,
)
from disuruhsuruh_rag.vector_store.qdrant import QdrantVectorStore

__all__ = [
    "BaseVectorStore",
    "ChromaVectorStore",
    "QdrantVectorStore",
    "create_vector_store",
    "COSINE_DISTANCE_METRIC",
    "MAX_COLLECTION_NAME_LENGTH",
    "MIN_COLLECTION_NAME_LENGTH",
    "generate_collection_name",
    "generate_temporary_collection_name",
    "validate_collection_compatibility",
    "CollectionConfigurationError",
    "CollectionInfo",
    "PromotionAmbiguousError",
    "PromotionNotAppliedError",
    "VectorDimensionMismatchError",
    "VectorSearchMatch",
    "VectorStoreConfigurationError",
    "VectorStoreError",
    "VectorStoreInsertionError",
]
