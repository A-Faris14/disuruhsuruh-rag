"""Data models and protocols for the embedding subsystem."""

from typing import List, Protocol, runtime_checkable
from pydantic import BaseModel, Field


class EmbeddingMetadata(BaseModel):
    """Metadata describing an embedding provider's configuration and properties."""

    provider_name: str = Field(..., description="Provider identifier (gemini, openai, bge_m3)")
    model_name: str = Field(..., description="Active embedding model name")
    dimensions: int = Field(..., gt=0, description="Vector dimension produced by this model")


class EmbeddingError(Exception):
    """Base exception for all embedding operations."""
    pass


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding provider configuration is missing, invalid, or unsupported."""
    pass


class EmbeddingValidationError(EmbeddingError):
    """Raised when input texts or output vectors fail validation checks."""
    pass


class EmbeddingProviderError(EmbeddingError):
    """Raised when external API or local model execution fails."""
    pass


@runtime_checkable
class BaseEmbeddingProvider(Protocol):
    """Common protocol that all embedding providers must implement."""

    @property
    def provider_name(self) -> str:
        """Name of the embedding provider."""
        ...

    @property
    def model_name(self) -> str:
        """Name of the underlying embedding model."""
        ...

    @property
    def dimensions(self) -> int:
        """Number of dimensions in generated embeddings."""
        ...

    def get_info(self) -> EmbeddingMetadata:
        """Return structured embedding metadata."""
        ...

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document texts into vector representations.

        Args:
            texts: List of non-empty text strings to embed.

        Returns:
            List of float vectors, exactly one per input text, preserving order.

        Raises:
            EmbeddingValidationError: If texts are empty or contain invalid values.
            EmbeddingProviderError: If the embedding call fails.
        """
        ...

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text into a vector representation.

        Args:
            text: Non-empty query string to embed.

        Returns:
            Vector of floats with length equal to self.dimensions.

        Raises:
            EmbeddingValidationError: If text is empty or produces invalid vector.
            EmbeddingProviderError: If the embedding call fails.
        """
        ...
