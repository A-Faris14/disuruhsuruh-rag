"""OpenAI embedding provider using the official openai SDK."""

import logging
from typing import List, Optional
from disuruhsuruh_rag.embeddings.base import AbstractEmbeddingProvider
from disuruhsuruh_rag.embeddings.models import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    EmbeddingValidationError,
)

logger = logging.getLogger(__name__)


class OpenAIEmbeddingProvider(AbstractEmbeddingProvider):
    """Embedding provider implementation using OpenAI."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "text-embedding-3-small",
        dimensions: int = 1536,
    ):
        if not api_key or not api_key.strip():
            raise EmbeddingConfigurationError(
                "OpenAI API key is missing. Set OPENAI_API_KEY environment variable."
            )

        super().__init__(
            provider_name="openai",
            model_name=model_name,
            dimensions=dimensions,
        )

        try:
            import openai

            self._client = openai.OpenAI(api_key=api_key.strip())
        except ImportError as e:
            raise EmbeddingConfigurationError(
                "openai package is not installed. Install via pip install openai"
            ) from e
        except Exception as e:
            raise EmbeddingConfigurationError(
                f"Failed to initialize OpenAI client: {e}"
            ) from e

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        cleaned_texts = self.validate_input_texts(texts)

        try:
            kwargs = {"dimensions": self.dimensions} if "text-embedding-3" in self.model_name else {}

            response = self._client.embeddings.create(
                model=self.model_name,
                input=cleaned_texts,
                **kwargs,
            )

            if not hasattr(response, "data") or not response.data:
                raise EmbeddingProviderError(
                    "OpenAI API returned an empty or invalid embeddings response"
                )

            sorted_data = sorted(response.data, key=lambda item: getattr(item, "index", 0))
            vectors = [item.embedding for item in sorted_data]

            return self.validate_batch_vectors(vectors, expected_count=len(cleaned_texts))

        except (EmbeddingConfigurationError, EmbeddingValidationError, EmbeddingProviderError):
            raise
        except Exception as e:
            error_msg = str(e)
            raise EmbeddingProviderError(f"OpenAI document embedding failed: {error_msg}") from e

    def embed_query(self, text: str) -> List[float]:
        cleaned_text = self.validate_query_text(text)

        try:
            kwargs = {"dimensions": self.dimensions} if "text-embedding-3" in self.model_name else {}

            response = self._client.embeddings.create(
                model=self.model_name,
                input=cleaned_text,
                **kwargs,
            )

            if not hasattr(response, "data") or not response.data:
                raise EmbeddingProviderError(
                    "OpenAI API returned an empty embedding for query"
                )

            vector = response.data[0].embedding
            return self.validate_vector(vector, label="OpenAI query vector")

        except (EmbeddingConfigurationError, EmbeddingValidationError, EmbeddingProviderError):
            raise
        except Exception as e:
            error_msg = str(e)
            raise EmbeddingProviderError(f"OpenAI query embedding failed: {error_msg}") from e
