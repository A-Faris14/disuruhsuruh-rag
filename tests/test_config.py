"""Unit tests for configuration loading and validation."""

import os
from pathlib import Path
from disuruhsuruh_rag.config.settings import Settings, get_settings


def test_default_settings():
    """Verify that default settings instantiate without errors."""
    settings = Settings()
    assert settings.environment == "development"
    assert settings.embedding_provider == "gemini"
    assert settings.llm_provider == "gemini"
    assert settings.retrieval_top_k == 3
    assert settings.retrieval_similarity_threshold is None
    assert settings.llm_temperature == 0.0
    assert settings.chroma_collection_name == "disuruhsuruh_kb"
    assert isinstance(settings.chroma_persist_directory, Path)


def test_custom_env_override(monkeypatch):
    """Verify that environment variables cleanly override defaults."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "5")
    monkeypatch.setenv("RETRIEVAL_SIMILARITY_THRESHOLD", "0.85")
    monkeypatch.setenv("GROQ_API_KEY", "mock-groq-key")
    monkeypatch.setenv("GROQ_LLM_MODEL", "custom-groq-model")
    monkeypatch.setenv("GEMINI_LLM_MODEL", "custom-gemini-model")
    monkeypatch.setenv("OPENAI_LLM_MODEL", "custom-openai-model")

    settings = Settings()
    assert settings.embedding_provider == "openai"
    assert settings.llm_provider == "groq"
    assert settings.retrieval_top_k == 5
    assert settings.retrieval_similarity_threshold == 0.85
    assert settings.groq_api_key == "mock-groq-key"
    assert settings.groq_llm_model == "custom-groq-model"
    assert settings.get_effective_llm_model() == "custom-groq-model"
    assert settings.get_effective_llm_model("gemini") == "custom-gemini-model"
    assert settings.get_effective_llm_model("openai") == "custom-openai-model"


def test_llm_model_override():
    """Verify explicit global llm_model overrides per-provider defaults."""
    settings = Settings(llm_model="global-override-model")
    assert settings.get_effective_llm_model("gemini") == "global-override-model"
    assert settings.get_effective_llm_model("groq") == "global-override-model"
    assert settings.get_effective_llm_model("openai") == "global-override-model"



def test_get_settings_singleton():
    """Verify cached get_settings returns consistent object."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
