"""Google Gemini embedding provider using the official google-genai SDK."""

import logging
from typing import List, Optional
from disuruhsuruh_rag.embeddings.base import AbstractEmbeddingProvider
from disuruhsuruh_rag.embeddings.models import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    EmbeddingValidationError,
)

logger = logging.getLogger(__name__)


class GeminiEmbeddingProvider(AbstractEmbeddingProvider):
    """Embedding provider implementation using Google Gemini."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-embedding-001",
        dimensions: int = 3072,
    ):
        if not api_key or not api_key.strip():
            raise EmbeddingConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY environment variable."
            )

        super().__init__(
            provider_name="gemini",
            model_name=model_name,
            dimensions=dimensions,
        )

        try:
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=api_key.strip())
            self._types = types
        except ImportError as e:
            raise EmbeddingConfigurationError(
                "google-genai package is not installed. Install via pip install google-genai"
            ) from e
        except Exception as e:
            raise EmbeddingConfigurationError(
                f"Failed to initialize Gemini client: {e}"
            ) from e

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        cleaned_texts = self.validate_input_texts(texts)

        try:
            config = self._types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=self.dimensions,
            )
            # Batch embedding call using google-genai client
            response = self._client.models.embed_content(
                model=self.model_name,
                contents=cleaned_texts,
                config=config,
            )

            if not hasattr(response, "embeddings") or not response.embeddings:
                raise EmbeddingProviderError(
                    "Gemini API returned an empty or invalid embeddings response"
                )

            vectors: List[List[float]] = []
            for item in response.embeddings:
                if hasattr(item, "values"):
                    vectors.append(list(item.values))
                elif isinstance(item, list):
                    vectors.append(list(item))
                else:
                    raise EmbeddingProviderError(
                        f"Unexpected embedding object type from Gemini API: {type(item).__name__}"
                    )

            return self.validate_batch_vectors(vectors, expected_count=len(cleaned_texts))

        except (EmbeddingConfigurationError, EmbeddingValidationError, EmbeddingProviderError):
            raise
        except Exception as e:
            error_msg = str(e)
            raise EmbeddingProviderError(f"Gemini document embedding failed: {error_msg}") from e

    def embed_query(self, text: str) -> List[float]:
        cleaned_text = self.validate_query_text(text)

        try:
            config = self._types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.dimensions,
            )
            response = self._client.models.embed_content(
                model=self.model_name,
                contents=cleaned_text,
                config=config,
            )

            if not hasattr(response, "embeddings") or not response.embeddings:
                raise EmbeddingProviderError(
                    "Gemini API returned an empty embedding for query"
                )

            first_item = response.embeddings[0]
            if hasattr(first_item, "values"):
                vector = list(first_item.values)
            elif isinstance(first_item, list):
                vector = list(first_item)
            else:
                raise EmbeddingProviderError(
                    f"Unexpected embedding object type from Gemini API: {type(first_item).__name__}"
                )

            return self.validate_vector(vector, label="Gemini query vector")

        except (EmbeddingConfigurationError, EmbeddingValidationError, EmbeddingProviderError):
            raise
        except Exception as e:
            error_msg = str(e)
            raise EmbeddingProviderError(f"Gemini query embedding failed: {error_msg}") from e
