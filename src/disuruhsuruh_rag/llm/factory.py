"""Centralized factory for instantiating LLM providers."""

from typing import Optional
from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.llm.exceptions import LLMConfigurationError
from disuruhsuruh_rag.llm.models import BaseLLMProvider


def create_llm_provider(
    settings: Optional[Settings] = None,
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> BaseLLMProvider:
    """Instantiate the active LLM provider based on configuration or explicit overrides.

    Args:
        settings: Optional Settings instance. Defaults to get_settings().
        provider_name: Optional override for active provider ("gemini", "groq", "openai").
        model_name: Optional override for model name.
        api_key: Optional explicit API key.
        temperature: Optional default temperature override.
        max_tokens: Optional default max tokens override.

    Returns:
        Configured BaseLLMProvider instance.

    Raises:
        LLMConfigurationError: If provider is unsupported or required configuration/key is missing.
        LLMInitializationError: If provider SDK initialization fails.
    """
    cfg = settings or get_settings()
    active_provider = (provider_name or cfg.llm_provider).lower().strip()

    eff_temp = cfg.llm_temperature if temperature is None else temperature
    eff_tokens = cfg.llm_max_tokens if max_tokens is None else max_tokens

    if active_provider == "gemini":
        from disuruhsuruh_rag.llm.providers.gemini import GeminiLLMProvider

        key = api_key or cfg.gemini_api_key
        if not key or not key.strip():
            raise LLMConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY environment variable."
            )
        eff_model = model_name or cfg.get_effective_llm_model("gemini")
        return GeminiLLMProvider(
            api_key=key.strip(),
            model_name=eff_model,
            default_temperature=eff_temp,
            default_max_tokens=eff_tokens,
        )

    elif active_provider == "groq":
        from disuruhsuruh_rag.llm.providers.groq import GroqLLMProvider

        key = api_key or cfg.groq_api_key
        if not key or not key.strip():
            raise LLMConfigurationError(
                "Groq API key is missing. Set GROQ_API_KEY environment variable."
            )
        eff_model = model_name or cfg.get_effective_llm_model("groq")
        return GroqLLMProvider(
            api_key=key.strip(),
            model_name=eff_model,
            default_temperature=eff_temp,
            default_max_tokens=eff_tokens,
        )

    elif active_provider == "openai":
        from disuruhsuruh_rag.llm.providers.openai import OpenAILLMProvider

        key = api_key or cfg.openai_api_key
        if not key or not key.strip():
            raise LLMConfigurationError(
                "OpenAI API key is missing. Set OPENAI_API_KEY environment variable."
            )
        eff_model = model_name or cfg.get_effective_llm_model("openai")
        return OpenAILLMProvider(
            api_key=key.strip(),
            model_name=eff_model,
            default_temperature=eff_temp,
            default_max_tokens=eff_tokens,
        )

    else:
        raise LLMConfigurationError(
            f"Unsupported LLM provider: '{active_provider}'. "
            f"Supported providers are: 'gemini', 'groq', 'openai'."
        )
