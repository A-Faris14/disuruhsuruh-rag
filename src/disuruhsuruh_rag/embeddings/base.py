"""Abstract base class and validation utilities for embedding providers."""

from abc import ABC, abstractmethod
import math
from typing import List
from disuruhsuruh_rag.embeddings.models import (
    BaseEmbeddingProvider,
    EmbeddingMetadata,
    EmbeddingValidationError,
)


class AbstractEmbeddingProvider(ABC, BaseEmbeddingProvider):
    """Abstract base class providing common validation and interface enforcement."""

    def __init__(self, provider_name: str, model_name: str, dimensions: int):
        self._provider_name = provider_name
        self._model_name = model_name
        self._dimensions = dimensions

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def get_info(self) -> EmbeddingMetadata:
        return EmbeddingMetadata(
            provider_name=self.provider_name,
            model_name=self.model_name,
            dimensions=self.dimensions,
        )

    def validate_input_texts(self, texts: List[str]) -> List[str]:
        """Validate a list of document texts before embedding."""
        if not isinstance(texts, list):
            raise EmbeddingValidationError(
                f"Expected input texts to be a list, got {type(texts).__name__}"
            )
        if len(texts) == 0:
            raise EmbeddingValidationError(
                "Document texts list cannot be empty. At least one text is required."
            )

        cleaned_texts: List[str] = []
        for idx, t in enumerate(texts):
            if not isinstance(t, str):
                raise EmbeddingValidationError(
                    f"Text at index {idx} must be a string, got {type(t).__name__}"
                )
            trimmed = t.strip()
            if not trimmed:
                raise EmbeddingValidationError(
                    f"Text at index {idx} cannot be empty or whitespace only"
                )
            cleaned_texts.append(trimmed)
        return cleaned_texts

    def validate_query_text(self, text: str) -> str:
        """Validate a query text before embedding."""
        if not isinstance(text, str):
            raise EmbeddingValidationError(
                f"Query text must be a string, got {type(text).__name__}"
            )
        trimmed = text.strip()
        if not trimmed:
            raise EmbeddingValidationError("Query text cannot be empty or whitespace only")
        return trimmed

    def validate_vector(self, vector: List[float], label: str = "vector") -> List[float]:
        """Validate that a vector has expected dimensions and finite float values."""
        if not isinstance(vector, list):
            raise EmbeddingValidationError(
                f"Expected {label} to be a list, got {type(vector).__name__}"
            )
        if len(vector) != self.dimensions:
            raise EmbeddingValidationError(
                f"Embedding dimension mismatch for {label}: expected {self.dimensions}, got {len(vector)}"
            )
        for idx, val in enumerate(vector):
            if not isinstance(val, (float, int)):
                raise EmbeddingValidationError(
                    f"Non-numeric value at index {idx} in {label}: {val!r}"
                )
            val_float = float(val)
            if math.isnan(val_float) or math.isinf(val_float):
                raise EmbeddingValidationError(
                    f"Invalid non-finite value (NaN/Inf) detected at index {idx} in {label}"
                )
        return [float(x) for x in vector]

    def validate_batch_vectors(
        self, vectors: List[List[float]], expected_count: int
    ) -> List[List[float]]:
        """Validate output vectors against expected count and dimensions."""
        if not isinstance(vectors, list):
            raise EmbeddingValidationError(
                f"Expected vectors batch to be a list, got {type(vectors).__name__}"
            )
        if len(vectors) != expected_count:
            raise EmbeddingValidationError(
                f"Vector count mismatch: input had {expected_count} texts, but provider returned {len(vectors)} vectors"
            )
        return [
            self.validate_vector(vec, label=f"vector at index {idx}")
            for idx, vec in enumerate(vectors)
        ]

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for documents."""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for query."""
        ...
