"""Unit tests for configuration loading and validation."""

import os
from pathlib import Path
import pytest
from pydantic import ValidationError
from disuruhsuruh_rag.config.settings import PROJECT_ROOT, Settings, get_settings


def test_default_settings():
    """Verify that default settings instantiate without errors."""
    settings = Settings(_env_file=None)
    assert settings.environment == "development"
    assert settings.embedding_provider == "gemini"
    assert settings.llm_provider == "gemini"
    assert settings.retrieval_top_k == 3
    assert settings.retrieval_similarity_threshold is None
    assert settings.llm_temperature == 0.0
    assert settings.llm_max_tokens == 1536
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
    monkeypatch.setenv("LLM_MAX_TOKENS", "2048")

    settings = Settings()
    assert settings.embedding_provider == "openai"
    assert settings.llm_provider == "groq"
    assert settings.retrieval_top_k == 5
    assert settings.retrieval_similarity_threshold == 0.85
    assert settings.llm_max_tokens == 2048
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


def test_default_paths_are_independent_of_cwd(monkeypatch, tmp_path):
    """Verify default resource paths resolve to PROJECT_ROOT regardless of working directory."""
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None)
    assert settings.chroma_persist_directory == (PROJECT_ROOT / "data" / "chromadb").resolve()
    assert settings.knowledge_base_path == (PROJECT_ROOT / "data" / "knowledge_base" / "faq.json").resolve()
    assert settings.chroma_persist_directory.is_absolute()
    assert settings.knowledge_base_path.is_absolute()


def test_explicit_absolute_and_relative_paths(monkeypatch, tmp_path):
    """Verify explicit absolute paths are preserved and relative env paths anchor to PROJECT_ROOT."""
    abs_chroma = tmp_path / "custom_chroma"
    abs_kb = tmp_path / "custom_faq.json"
    s_abs = Settings(
        _env_file=None,
        chroma_persist_directory=abs_chroma,
        knowledge_base_path=abs_kb,
    )
    assert s_abs.chroma_persist_directory == abs_chroma
    assert s_abs.knowledge_base_path == abs_kb

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", "./custom_data/chroma")
    monkeypatch.setenv("KNOWLEDGE_BASE_PATH", "custom_data/faq.json")
    s_rel = Settings(_env_file=None)
    assert s_rel.chroma_persist_directory == (PROJECT_ROOT / "custom_data" / "chroma").resolve()
    assert s_rel.knowledge_base_path == (PROJECT_ROOT / "custom_data" / "faq.json").resolve()


def test_knowledge_base_format_default_and_override(monkeypatch):
    """Verify knowledge_base_format defaults to 'faq', accepts 'document', and rejects invalid values."""
    default_settings = Settings(_env_file=None)
    assert default_settings.knowledge_base_format == "faq"
    assert default_settings.knowledge_base_path == (PROJECT_ROOT / "data" / "knowledge_base" / "faq.json").resolve()

    monkeypatch.setenv("KNOWLEDGE_BASE_FORMAT", "document")
    doc_settings = Settings(_env_file=None)
    assert doc_settings.knowledge_base_format == "document"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, knowledge_base_format="invalid_format")


def test_qdrant_collection_alias_default_override_and_validation(monkeypatch):
    """Verify QDRANT_COLLECTION_ALIAS defaults to disuruhsuruh_active and validates format."""
    default_settings = Settings(_env_file=None)
    assert default_settings.qdrant_collection_alias == "disuruhsuruh_active"

    monkeypatch.setenv("QDRANT_COLLECTION_ALIAS", "  custom_alias_v2  ")
    custom_settings = Settings(_env_file=None)
    assert custom_settings.qdrant_collection_alias == "custom_alias_v2"

    for bad_alias in ["", "   ", "ab", "a" * 64, "-bad_start", "bad_end-", "bad alias!"]:
        with pytest.raises(ValidationError):
            Settings(_env_file=None, qdrant_collection_alias=bad_alias)
