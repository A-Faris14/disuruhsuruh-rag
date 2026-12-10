"""Configuration models and loader for Disuruhsuruh RAG."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_project_root() -> Path:
    """Resolve the project root directory independently of the current working directory."""
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").exists() or (candidate / "data").exists():
        return candidate
    return Path.cwd()


PROJECT_ROOT = get_project_root()


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables and/or .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General Environment
    environment: str = Field(default="development", description="Runtime environment")
    log_level: str = Field(default="INFO", description="Logging verbosity")

    # Embedding Provider Configuration
    # Supported: "gemini", "openai", "bge_m3" (accepts "bge-m3" for backward compatibility)
    embedding_provider: Literal["gemini", "openai", "bge_m3", "bge-m3"] = Field(
        default="gemini",
        description="Active embedding provider candidate",
    )

    # Gemini Embedding Settings
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini embedding model identifier",
    )
    gemini_embedding_dimensions: int = Field(
        default=3072,
        gt=0,
        description="Output dimensions for Gemini embedding",
    )
    gemini_api_key: Optional[str] = Field(
        default=None,
        description="Google Gemini API key",
    )

    # OpenAI Embedding Settings
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model identifier",
    )
    openai_embedding_dimensions: int = Field(
        default=1536,
        gt=0,
        description="Output dimensions for OpenAI embedding",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key",
    )

    # BGE-M3 Local Embedding Settings
    bge_m3_model: str = Field(
        default="BAAI/bge-m3",
        description="HuggingFace model identifier for BGE-M3",
    )
    bge_m3_dimensions: int = Field(
        default=1024,
        gt=0,
        description="Output dimensions for BGE-M3 embedding",
    )

    # Legacy/Fallback Embedding setting for backward compatibility
    embedding_model: Optional[str] = Field(
        default=None,
        description="Legacy fallback embedding model setting",
    )

    # LLM Provider Configuration
    llm_provider: Literal["gemini", "groq", "openai"] = Field(
        default="gemini",
        description="Active LLM provider candidate",
    )
    gemini_llm_model: str = Field(
        default="gemini-3.8-flash",
        description="Gemini LLM model identifier",
    )
    groq_llm_model: str = Field(
        default="openai/gpt-oss-120b",
        description="Groq LLM model identifier",
    )
    openai_llm_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI LLM model identifier",
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="Optional explicit override model identifier across providers",
    )
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Groq API key",
    )

    def get_effective_llm_model(self, provider: Optional[str] = None) -> str:
        """Return the effective LLM model for the given or active provider."""
        if self.llm_model:
            return self.llm_model
        target_provider = (provider or self.llm_provider).lower()
        if target_provider == "gemini":
            return self.gemini_llm_model
        elif target_provider == "groq":
            return self.groq_llm_model
        elif target_provider == "openai":
            return self.openai_llm_model
        return self.gemini_llm_model


    # Vector Store Configuration
    vector_store_provider: Literal["chroma", "qdrant"] = Field(
        default="chroma",
        description="Active vector store backend ('chroma' or 'qdrant')",
    )

    # ChromaDB Configuration
    chroma_persist_directory: Path = Field(
        default=Path("./data/chromadb"),
        description="Local directory for ChromaDB vector store",
    )
    chroma_collection_name: str = Field(
        default="disuruhsuruh_kb",
        description="Collection name inside ChromaDB",
    )

    # Qdrant Cloud Configuration (Required only when vector_store_provider == 'qdrant')
    qdrant_url: Optional[str] = Field(
        default=None,
        description="Qdrant Cloud or remote Qdrant endpoint URL",
    )
    qdrant_api_key: Optional[str] = Field(
        default=None,
        description="Qdrant API key",
    )
    qdrant_collection_alias: str = Field(
        default="disuruhsuruh_active",
        description="Stable logical Qdrant alias name used by indexing and retrieval",
    )

    @field_validator("qdrant_collection_alias", mode="before")
    @classmethod
    def validate_qdrant_collection_alias(cls, value: object) -> str:
        """Validate Qdrant logical alias name (3-63 chars, alphanumeric/underscore/hyphen)."""
        if not isinstance(value, str):
            raise ValueError("QDRANT_COLLECTION_ALIAS must be a string.")
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("QDRANT_COLLECTION_ALIAS cannot be empty or whitespace only.")
        if not (3 <= len(trimmed) <= 63):
            raise ValueError(
                f"QDRANT_COLLECTION_ALIAS must be 3-63 characters, got {len(trimmed)}."
            )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*[A-Za-z0-9]", trimmed):
            raise ValueError(
                "QDRANT_COLLECTION_ALIAS must start and end with an alphanumeric character "
                "and contain only letters, digits, underscores, or hyphens."
            )
        return trimmed

    # Retrieval and Generation Parameters
    retrieval_top_k: int = Field(
        default=3,
        ge=1,
        description="Number of relevant documents to retrieve",
    )
    retrieval_similarity_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional similarity score threshold for filtering (default: None, uncalibrated)",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Temperature for generation (0.0 for deterministic answers)",
    )
    llm_max_tokens: int = Field(
        default=1536,
        ge=1,
        description="Maximum token count for LLM response",
    )

    # Knowledge Base Path & Format
    knowledge_base_format: Literal["faq", "document"] = Field(
        default="faq",
        description="Knowledge base input format ('faq' or 'document')",
    )
    knowledge_base_path: Path = Field(
        default=Path("./data/knowledge_base/faq.json"),
        description="Path to knowledge base JSON file",
    )

    @field_validator("chroma_persist_directory", "knowledge_base_path", mode="after")
    @classmethod
    def resolve_relative_to_project_root(cls, value: Path) -> Path:
        """Anchor relative resource paths to PROJECT_ROOT while preserving explicit absolute paths."""
        path_obj = Path(value)
        if path_obj.is_absolute():
            return path_obj
        return (PROJECT_ROOT / path_obj).resolve()


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton instance of Settings."""
    return Settings()
