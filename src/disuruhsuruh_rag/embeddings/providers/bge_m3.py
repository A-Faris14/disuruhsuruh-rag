"""BGE-M3 local embedding provider using SentenceTransformers."""

import logging
import threading
from typing import List, Optional
from disuruhsuruh_rag.embeddings.base import AbstractEmbeddingProvider
from disuruhsuruh_rag.embeddings.models import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
    EmbeddingValidationError,
)

logger = logging.getLogger(__name__)


class BGEM3EmbeddingProvider(AbstractEmbeddingProvider):
    """Embedding provider implementation using BAAI/bge-m3 on local CPU."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dimensions: int = 1024,
        device: str = "cpu",
    ):
        super().__init__(
            provider_name="bge_m3",
            model_name=model_name,
            dimensions=dimensions,
        )
        self._device = device
        self._model: Optional[object] = None  # Lazily loaded
        self._model_lock = threading.Lock()

    def _ensure_model_loaded(self) -> object:
        """Lazily load SentenceTransformer model on first call in a thread-safe manner."""
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is not None:
                return self._model

            try:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    f"Loading local BGE-M3 model '{self.model_name}' on device '{self._device}'..."
                )
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self._device,
                )
                return self._model
            except ImportError as e:
                raise EmbeddingConfigurationError(
                    "Optional local embedding dependencies are not installed. "
                    "Install them via: pip install sentence-transformers torch "
                    "or pip install \".[local-embeddings]\""
                ) from e
            except Exception as e:
                raise EmbeddingProviderError(
                    f"Failed to load local BGE-M3 model '{self.model_name}': {e}"
                ) from e

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        cleaned_texts = self.validate_input_texts(texts)
        model = self._ensure_model_loaded()

        try:
            embeddings = model.encode(
                cleaned_texts,
                batch_size=16,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            # Support both numpy arrays and lists of lists from mock/real encode
            vectors: List[List[float]] = []
            for item in embeddings:
                if hasattr(item, "tolist"):
                    vectors.append(item.tolist())
                elif isinstance(item, list):
                    vectors.append(list(item))
                else:
                    vectors.append(list(item))

            return self.validate_batch_vectors(vectors, expected_count=len(cleaned_texts))

        except (EmbeddingConfigurationError, EmbeddingValidationError, EmbeddingProviderError):
            raise
        except Exception as e:
            raise EmbeddingProviderError(
                f"BGE-M3 local document embedding failed: {e}"
            ) from e

    def embed_query(self, text: str) -> List[float]:
        cleaned_text = self.validate_query_text(text)
        model = self._ensure_model_loaded()

        try:
            embedding = model.encode(
                cleaned_text,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            if hasattr(embedding, "tolist"):
                vector: List[float] = embedding.tolist()
            elif isinstance(embedding, list):
                vector = list(embedding)
            else:
                vector = list(embedding)

            return self.validate_vector(vector, label="BGE-M3 query vector")

        except (EmbeddingConfigurationError, EmbeddingValidationError, EmbeddingProviderError):
            raise
        except Exception as e:
            raise EmbeddingProviderError(f"BGE-M3 local query embedding failed: {e}") from e
