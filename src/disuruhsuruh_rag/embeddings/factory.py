"""Factory for instantiating embedding providers based on central configuration."""

from typing import Optional
from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.embeddings.models import (
    BaseEmbeddingProvider,
    EmbeddingConfigurationError,
)
from disuruhsuruh_rag.embeddings.providers.gemini import GeminiEmbeddingProvider
from disuruhsuruh_rag.embeddings.providers.openai import OpenAIEmbeddingProvider
from disuruhsuruh_rag.embeddings.providers.bge_m3 import BGEM3EmbeddingProvider


def create_embedding_provider(
    settings: Optional[Settings] = None,
) -> BaseEmbeddingProvider:
    """Instantiate the active embedding provider based on central Settings.

    Args:
        settings: Optional Settings instance. Defaults to get_settings().

    Returns:
        Configured BaseEmbeddingProvider instance.

    Raises:
        EmbeddingConfigurationError: If provider name is unsupported or configuration is invalid.
    """
    cfg = settings or get_settings()
    provider_name = cfg.embedding_provider.lower().replace("-", "_")

    if provider_name == "gemini":
        return GeminiEmbeddingProvider(
            api_key=cfg.gemini_api_key,
            model_name=cfg.gemini_embedding_model,
            dimensions=cfg.gemini_embedding_dimensions,
        )

    elif provider_name == "openai":
        return OpenAIEmbeddingProvider(
            api_key=cfg.openai_api_key,
            model_name=cfg.openai_embedding_model,
            dimensions=cfg.openai_embedding_dimensions,
        )

    elif provider_name in ("bge_m3", "bgem3"):
        return BGEM3EmbeddingProvider(
            model_name=cfg.bge_m3_model,
            dimensions=cfg.bge_m3_dimensions,
            device="cpu",
        )

    else:
        raise EmbeddingConfigurationError(
            f"Unsupported embedding provider: '{cfg.embedding_provider}'. "
            f"Supported providers are: 'gemini', 'openai', 'bge_m3'."
        )
