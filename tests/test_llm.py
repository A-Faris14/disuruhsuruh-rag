"""Comprehensive unit tests for the LLM subsystem."""

import os
import time
from unittest.mock import MagicMock, patch
import pytest

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.llm import (
    AbstractLLMProvider,
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMError,
    LLMInitializationError,
    LLMInvalidParametersError,
    LLMMetadata,
    LLMNetworkError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMUnavailableError,
    create_llm_provider,
)
from disuruhsuruh_rag.llm.exceptions import sanitize_sensitive_text
from disuruhsuruh_rag.llm.providers.gemini import GeminiLLMProvider
from disuruhsuruh_rag.llm.providers.groq import GroqLLMProvider
from disuruhsuruh_rag.llm.providers.openai import OpenAILLMProvider


# ---------------------------------------------------------------------------
# 1. Interface and Data Models
# ---------------------------------------------------------------------------
def test_llm_response_model_validation():
    """Verify LLMResponse requires essential fields and accepts optional usage."""
    resp = LLMResponse(
        text="Halo! Ada yang bisa kami bantu?",
        provider_name="gemini",
        model_name="gemini-3.8-flash",
        duration_seconds=0.45,
    )
    assert resp.text == "Halo! Ada yang bisa kami bantu?"
    assert resp.provider_name == "gemini"
    assert resp.model_name == "gemini-3.8-flash"
    assert resp.duration_seconds == 0.45
    assert resp.input_tokens is None
    assert resp.output_tokens is None
    assert resp.total_tokens is None
    assert resp.finish_reason is None

    # With full usage metadata
    resp_full = LLMResponse(
        text="Jawaban lengkap",
        provider_name="openai",
        model_name="gpt-4o-mini",
        input_tokens=15,
        output_tokens=30,
        total_tokens=45,
        duration_seconds=0.82,
        finish_reason="stop",
    )
    assert resp_full.input_tokens == 15
    assert resp_full.output_tokens == 30
    assert resp_full.total_tokens == 45
    assert resp_full.finish_reason == "stop"


def test_llm_metadata_model():
    """Verify LLMMetadata structure."""
    meta = LLMMetadata(
        provider_name="groq",
        model_name="openai/gpt-oss-120b",
        default_temperature=0.2,
        default_max_tokens=256,
    )
    assert meta.provider_name == "groq"
    assert meta.model_name == "openai/gpt-oss-120b"
    assert meta.default_temperature == 0.2
    assert meta.default_max_tokens == 256


class DummyLLMProvider(AbstractLLMProvider):
    """Concrete provider subclass for testing base class behaviors."""

    def __init__(self):
        super().__init__(
            provider_name="dummy",
            model_name="dummy-model",
            default_temperature=0.3,
            default_max_tokens=100,
        )

    def generate_response(
        self,
        prompt: str,
        system_instruction=None,
        temperature=None,
        max_tokens=None,
    ) -> LLMResponse:
        p = self.validate_prompt(prompt)
        s = self.validate_system_instruction(system_instruction)
        t, m = self.resolve_parameters(temperature, max_tokens)
        return LLMResponse(
            text=f"Dummy reply to: {p}",
            provider_name=self.provider_name,
            model_name=self.model_name,
            duration_seconds=0.01,
        )


def test_base_class_protocol_and_info():
    """Verify AbstractLLMProvider satisfies BaseLLMProvider protocol."""
    provider = DummyLLMProvider()
    assert isinstance(provider, BaseLLMProvider)
    info = provider.get_info()
    assert info.provider_name == "dummy"
    assert info.model_name == "dummy-model"
    assert info.default_temperature == 0.3
    assert info.default_max_tokens == 100


def test_prompt_validation():
    """Verify prompt validation rejects invalid or empty strings."""
    provider = DummyLLMProvider()
    assert provider.validate_prompt("  Halo admin   ") == "Halo admin"

    with pytest.raises(LLMInvalidParametersError, match="cannot be empty"):
        provider.validate_prompt("")

    with pytest.raises(LLMInvalidParametersError, match="cannot be empty"):
        provider.validate_prompt("    ")

    with pytest.raises(LLMInvalidParametersError, match="must be a string"):
        provider.validate_prompt(123)  # type: ignore


def test_system_instruction_validation():
    """Verify system instruction validation."""
    provider = DummyLLMProvider()
    assert provider.validate_system_instruction(None) is None
    assert provider.validate_system_instruction("   ") is None
    assert provider.validate_system_instruction("  Kamu adalah CS.  ") == "Kamu adalah CS."

    with pytest.raises(LLMInvalidParametersError, match="must be a string"):
        provider.validate_system_instruction(999)  # type: ignore


def test_parameter_resolution():
    """Verify parameter bounds and defaults."""
    provider = DummyLLMProvider()
    # Uses defaults when None
    t, m = provider.resolve_parameters(None, None)
    assert t == 0.3
    assert m == 100

    # Overrides when valid
    t, m = provider.resolve_parameters(temperature=0.8, max_tokens=300)
    assert t == 0.8
    assert m == 300

    # Temperature bounds
    with pytest.raises(LLMInvalidParametersError, match="between 0.0 and 2.0"):
        provider.resolve_parameters(temperature=-0.1)

    with pytest.raises(LLMInvalidParametersError, match="between 0.0 and 2.0"):
        provider.resolve_parameters(temperature=2.5)

    with pytest.raises(LLMInvalidParametersError, match="must be numeric"):
        provider.resolve_parameters(temperature="warm")  # type: ignore

    # Max tokens bounds
    with pytest.raises(LLMInvalidParametersError, match="must be positive"):
        provider.resolve_parameters(max_tokens=0)

    with pytest.raises(LLMInvalidParametersError, match="must be positive"):
        provider.resolve_parameters(max_tokens=-50)

    with pytest.raises(LLMInvalidParametersError, match="must be an integer"):
        provider.resolve_parameters(max_tokens="512")  # type: ignore


# ---------------------------------------------------------------------------
# 2. Provider Factory
# ---------------------------------------------------------------------------
def test_create_llm_provider_gemini():
    """Verify factory instantiates Gemini provider."""
    settings = Settings(gemini_api_key="mock-gemini-key", llm_provider="gemini")
    with patch("google.genai.Client"):
        provider = create_llm_provider(settings)
        assert provider.provider_name == "gemini"
        assert provider.model_name == settings.gemini_llm_model


def test_create_llm_provider_groq():
    """Verify factory instantiates Groq provider."""
    settings = Settings(groq_api_key="mock-groq-key", llm_provider="groq")
    with patch("groq.Groq"):
        provider = create_llm_provider(settings)
        assert provider.provider_name == "groq"
        assert provider.model_name == settings.groq_llm_model


def test_create_llm_provider_openai():
    """Verify factory instantiates OpenAI provider."""
    settings = Settings(openai_api_key="mock-openai-key", llm_provider="openai")
    with patch("openai.OpenAI"):
        provider = create_llm_provider(settings)
        assert provider.provider_name == "openai"
        assert provider.model_name == settings.openai_llm_model


def test_create_llm_provider_unsupported():
    """Verify factory rejects unsupported provider name."""
    settings = Settings(llm_provider="gemini")
    with pytest.raises(LLMConfigurationError, match="Unsupported LLM provider: 'anthropic'"):
        create_llm_provider(settings, provider_name="anthropic")


def test_create_llm_provider_missing_api_key():
    """Verify factory raises clear error when API key is missing."""
    settings = Settings(gemini_api_key=None, groq_api_key=None, openai_api_key=None)

    with pytest.raises(LLMConfigurationError, match="Gemini API key is missing"):
        create_llm_provider(settings, provider_name="gemini")

    with pytest.raises(LLMConfigurationError, match="Groq API key is missing"):
        create_llm_provider(settings, provider_name="groq")

    with pytest.raises(LLMConfigurationError, match="OpenAI API key is missing"):
        create_llm_provider(settings, provider_name="openai")


def test_unused_providers_not_initialized():
    """Verify selecting Gemini does not require or touch Groq or OpenAI clients."""
    settings = Settings(
        gemini_api_key="mock-gemini-key",
        groq_api_key=None,
        openai_api_key=None,
        llm_provider="gemini",
    )
    with patch("google.genai.Client") as mock_gemini, patch("groq.Groq") as mock_groq, patch("openai.OpenAI") as mock_openai:
        provider = create_llm_provider(settings)
        assert provider.provider_name == "gemini"
        mock_gemini.assert_called_once()
        mock_groq.assert_not_called()
        mock_openai.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Gemini Provider Adapter
# ---------------------------------------------------------------------------
def test_gemini_generate_response_success():
    """Verify Gemini request mapping and response extraction."""
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Mock generate_content response
        mock_response = MagicMock()
        mock_response.text = "Layanan antar barang mencakup radius 15 km."
        mock_response.usage_metadata.prompt_token_count = 25
        mock_response.usage_metadata.candidates_token_count = 12
        mock_response.usage_metadata.total_token_count = 37

        mock_candidate = MagicMock()
        mock_candidate.finish_reason = "STOP"
        mock_response.candidates = [mock_candidate]

        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiLLMProvider(
            api_key="mock-gemini-key",
            model_name="gemini-3.8-flash",
            default_temperature=0.1,
            default_max_tokens=256,
        )

        resp = provider.generate_response(
            prompt="Berapa radius layanan?",
            system_instruction="Jawab singkat.",
            temperature=0.2,
            max_tokens=128,
        )

        assert resp.text == "Layanan antar barang mencakup radius 15 km."
        assert resp.provider_name == "gemini"
        assert resp.model_name == "gemini-3.8-flash"
        assert resp.input_tokens == 25
        assert resp.output_tokens == 12
        assert resp.total_tokens == 37
        assert resp.finish_reason == "STOP"
        assert resp.duration_seconds >= 0.0

        # Check call arguments
        mock_client.models.generate_content.assert_called_once()
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.8-flash"
        assert call_kwargs["contents"] == "Berapa radius layanan?"
        assert call_kwargs["config"].temperature == 0.2
        assert call_kwargs["config"].max_output_tokens == 128
        assert call_kwargs["config"].system_instruction == "Jawab singkat."


def test_gemini_generate_response_empty_text():
    """Verify Gemini empty response raises LLMEmptyResponseError."""
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = ""
        mock_response.candidates = []
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiLLMProvider(api_key="mock-key")
        with pytest.raises(LLMEmptyResponseError, match="empty or whitespace-only"):
            provider.generate_response("Halo")


def test_gemini_error_wrapping():
    """Verify Gemini exceptions are mapped to project-level exceptions."""
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        provider = GeminiLLMProvider(api_key="mock-key")

        # 401 Authentication
        mock_client.models.generate_content.side_effect = Exception("401 API_KEY_INVALID: bad credentials")
        with pytest.raises(LLMAuthenticationError, match="authentication failed"):
            provider.generate_response("Test")

        # 429 Rate limit
        mock_client.models.generate_content.side_effect = Exception("429 RESOURCE_EXHAUSTED: quota exceeded")
        with pytest.raises(LLMRateLimitError, match="rate limit or quota"):
            provider.generate_response("Test")

        # Connection error
        mock_client.models.generate_content.side_effect = Exception("Failed to establish connection: timed out")
        with pytest.raises(LLMNetworkError, match="network or connection"):
            provider.generate_response("Test")

        # 503 Unavailable
        mock_client.models.generate_content.side_effect = Exception("503 UNAVAILABLE: The model is overloaded. Please try again later.")
        with pytest.raises(LLMUnavailableError, match="service temporarily unavailable"):
            provider.generate_response("Test")

        # Generic API error
        mock_client.models.generate_content.side_effect = Exception("Internal server error 500")
        with pytest.raises(LLMProviderError, match="generation failed"):
            provider.generate_response("Test")


def test_gemini_native_retry_configuration():
    """Verify Gemini client is configured with official SDK HttpRetryOptions."""
    with patch("google.genai.Client") as mock_client_cls:
        provider = GeminiLLMProvider(api_key="mock-gemini-key")
        mock_client_cls.assert_called_once()
        call_kwargs = mock_client_cls.call_args.kwargs
        assert "http_options" in call_kwargs

        http_options = call_kwargs["http_options"]
        assert http_options is not None
        retry_options = getattr(http_options, "retry_options", None)
        assert retry_options is not None
        assert retry_options.attempts == 3
        assert retry_options.initial_delay == 1.0
        assert retry_options.max_delay == 4.0
        assert retry_options.exp_base == 2.0
        assert retry_options.jitter == 1.0
        assert retry_options.http_status_codes == [408, 429, 500, 502, 503, 504]


def test_gemini_custom_http_options_override():
    """Verify explicit http_options override is respected during initialization."""
    with patch("google.genai.Client") as mock_client_cls:
        custom_options = MagicMock()
        provider = GeminiLLMProvider(api_key="mock-key", http_options=custom_options)
        assert provider._http_options is custom_options
        mock_client_cls.assert_called_once_with(api_key="mock-key", http_options=custom_options)


def test_gemini_503_api_error_classification():
    """Verify APIError with code 503 maps to LLMUnavailableError with preserved original error."""
    with patch("google.genai.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        provider = GeminiLLMProvider(api_key="mock-key")

        class MockAPIError(Exception):
            code = 503
            message = "The model is overloaded. Please try again later."
            status = "UNAVAILABLE"

        orig_err = MockAPIError("503 UNAVAILABLE")
        mock_client.models.generate_content.side_effect = orig_err

        with pytest.raises(LLMUnavailableError) as exc_info:
            provider.generate_response("Test")

        assert exc_info.value.original_error is orig_err
        assert "temporarily unavailable" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 4. Groq Provider Adapter
# ---------------------------------------------------------------------------
def test_groq_generate_response_success():
    """Verify Groq request mapping and response extraction."""
    with patch("groq.Groq") as mock_groq_cls:
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "Tarif bersih rumah mulai Rp 50.000."
        mock_choice.finish_reason = "stop"

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 18
        mock_response.usage.completion_tokens = 9
        mock_response.usage.total_tokens = 27

        mock_client.chat.completions.create.return_value = mock_response

        provider = GroqLLMProvider(
            api_key="mock-groq-key",
            model_name="openai/gpt-oss-120b",
            default_temperature=0.0,
            default_max_tokens=512,
        )

        resp = provider.generate_response(
            prompt="Berapa tarif bersih rumah?",
            system_instruction="Jawab ramah.",
        )

        assert resp.text == "Tarif bersih rumah mulai Rp 50.000."
        assert resp.provider_name == "groq"
        assert resp.model_name == "openai/gpt-oss-120b"
        assert resp.input_tokens == 18
        assert resp.output_tokens == 9
        assert resp.total_tokens == 27
        assert resp.finish_reason == "stop"

        # Check call arguments
        mock_client.chat.completions.create.assert_called_once_with(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "Jawab ramah."},
                {"role": "user", "content": "Berapa tarif bersih rumah?"},
            ],
            temperature=0.0,
            max_tokens=512,
        )


def test_groq_optional_metadata_handling():
    """Verify Groq handles missing usage metadata gracefully."""
    with patch("groq.Groq") as mock_groq_cls:
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "Jawaban tanpa usage."
        mock_choice.finish_reason = None

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response

        provider = GroqLLMProvider(api_key="mock-groq-key")
        resp = provider.generate_response("Halo")

        assert resp.text == "Jawaban tanpa usage."
        assert resp.input_tokens is None
        assert resp.output_tokens is None
        assert resp.total_tokens is None
        assert resp.finish_reason is None


def test_groq_error_wrapping():
    """Verify Groq SDK exceptions are mapped to project-level exceptions."""
    with patch("groq.Groq") as mock_groq_cls:
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client
        provider = GroqLLMProvider(api_key="mock-groq-key")

        # 401 Auth
        mock_client.chat.completions.create.side_effect = Exception("401 Invalid API Key provided")
        with pytest.raises(LLMAuthenticationError, match="authentication failed"):
            provider.generate_response("Test")

        # 429 Rate limit
        mock_client.chat.completions.create.side_effect = Exception("429 Rate limit reached for model")
        with pytest.raises(LLMRateLimitError, match="rate limit"):
            provider.generate_response("Test")

        # Network error
        mock_client.chat.completions.create.side_effect = Exception("Connection timeout while contacting Groq")
        with pytest.raises(LLMNetworkError, match="network error"):
            provider.generate_response("Test")

        # Empty response
        mock_resp = MagicMock()
        mock_resp.choices = []
        mock_client.chat.completions.create.side_effect = None
        mock_client.chat.completions.create.return_value = mock_resp
        with pytest.raises(LLMEmptyResponseError, match="empty choices"):
            provider.generate_response("Test")


# ---------------------------------------------------------------------------
# 5. OpenAI Provider Adapter
# ---------------------------------------------------------------------------
def test_openai_generate_response_success():
    """Verify OpenAI request mapping and response extraction."""
    with patch("openai.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "Titip beli dilayani selama jam kerja UMKM."
        mock_choice.finish_reason = "stop"

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage.prompt_tokens = 20
        mock_response.usage.completion_tokens = 10
        mock_response.usage.total_tokens = 30

        mock_client.chat.completions.create.return_value = mock_response

        provider = OpenAILLMProvider(
            api_key="mock-openai-key",
            model_name="gpt-4o-mini",
            default_temperature=0.0,
            default_max_tokens=512,
        )

        resp = provider.generate_response(
            prompt="Apakah titip beli buka?",
            system_instruction="Jawab resmi.",
        )

        assert resp.text == "Titip beli dilayani selama jam kerja UMKM."
        assert resp.provider_name == "openai"
        assert resp.model_name == "gpt-4o-mini"
        assert resp.input_tokens == 20
        assert resp.output_tokens == 10
        assert resp.total_tokens == 30
        assert resp.finish_reason == "stop"

        mock_client.chat.completions.create.assert_called_once_with(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Jawab resmi."},
                {"role": "user", "content": "Apakah titip beli buka?"},
            ],
            temperature=0.0,
            max_tokens=512,
        )


def test_openai_error_wrapping():
    """Verify OpenAI SDK exceptions are wrapped appropriately."""
    with patch("openai.OpenAI") as mock_openai_cls:
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        provider = OpenAILLMProvider(api_key="mock-openai-key")

        # 401 Auth
        mock_client.chat.completions.create.side_effect = Exception("401 Incorrect API key provided")
        with pytest.raises(LLMAuthenticationError, match="authentication failed"):
            provider.generate_response("Test")

        # 429 Rate limit
        mock_client.chat.completions.create.side_effect = Exception("429 You exceeded your current quota")
        with pytest.raises(LLMRateLimitError, match="rate limit"):
            provider.generate_response("Test")

        # Network error
        mock_client.chat.completions.create.side_effect = Exception("APIConnectionError: connection timed out")
        with pytest.raises(LLMNetworkError, match="network error"):
            provider.generate_response("Test")

        # Empty response
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock(message=MagicMock(content=""))]
        mock_client.chat.completions.create.side_effect = None
        mock_client.chat.completions.create.return_value = mock_resp
        with pytest.raises(LLMEmptyResponseError, match="empty or whitespace-only"):
            provider.generate_response("Test")


# ---------------------------------------------------------------------------
# 6. Sensitive Text Sanitization
# ---------------------------------------------------------------------------
def test_sanitize_sensitive_text():
    """Verify API keys are masked in error messages."""
    raw_msg = (
        "Failed with key sk-abcdef1234567890abcdef and gsk_12345678abcdefgh "
        "and AIzaSyD12345678abc and AQ.a1B2c3D4e5F6g7H8"
    )
    clean = sanitize_sensitive_text(raw_msg)
    assert "sk-abcdef12***" in clean
    assert "gsk_12345678***" in clean
    assert "AIzaSyD12345***" in clean
    assert "AQ.a1B2c3D4***" in clean
    assert "1234567890abcdef" not in clean
    assert "e5F6g7H8" not in clean



def test_gemini_default_model_and_override():
    """Verify Gemini uses gemini-3.8-flash by default and supports explicit overrides."""
    with patch("google.genai.Client"):
        # Default model
        p_default = GeminiLLMProvider(api_key="mock-key")
        assert p_default.model_name == "gemini-3.8-flash"

        # Explicit override
        p_override = GeminiLLMProvider(api_key="mock-key", model_name="custom-gemini-model")
        assert p_override.model_name == "custom-gemini-model"

        # Factory with default settings (ignoring local .env overrides)
        s_default = Settings(_env_file=None, gemini_api_key="mock-key")
        p_factory_default = create_llm_provider(settings=s_default, provider_name="gemini")
        assert p_factory_default.model_name == "gemini-3.8-flash"

        # Factory with settings override
        s_override = Settings(_env_file=None, gemini_api_key="mock-key", gemini_llm_model="gemini-custom-from-env")
        p_factory_override = create_llm_provider(settings=s_override, provider_name="gemini")
        assert p_factory_override.model_name == "gemini-custom-from-env"

        # Factory with explicit parameter override
        p_param_override = create_llm_provider(
            settings=s_default, provider_name="gemini", model_name="gemini-param-override"
        )
        assert p_param_override.model_name == "gemini-param-override"


def test_groq_default_model_and_override():
    """Verify Groq uses openai/gpt-oss-120b by default and supports explicit overrides."""
    with patch("groq.Groq"):
        # Default model
        p_default = GroqLLMProvider(api_key="mock-key")
        assert p_default.model_name == "openai/gpt-oss-120b"

        # Explicit override
        p_override = GroqLLMProvider(api_key="mock-key", model_name="custom-groq-model")
        assert p_override.model_name == "custom-groq-model"

        # Factory with default settings (ignoring local .env overrides)
        s_default = Settings(_env_file=None, groq_api_key="mock-key")
        p_factory_default = create_llm_provider(settings=s_default, provider_name="groq")
        assert p_factory_default.model_name == "openai/gpt-oss-120b"

        # Factory with settings override
        s_override = Settings(_env_file=None, groq_api_key="mock-key", groq_llm_model="groq-custom-from-env")
        p_factory_override = create_llm_provider(settings=s_override, provider_name="groq")
        assert p_factory_override.model_name == "groq-custom-from-env"

        # Factory with explicit parameter override
        p_param_override = create_llm_provider(
            settings=s_default, provider_name="groq", model_name="groq-param-override"
        )
        assert p_param_override.model_name == "groq-param-override"

        # Factory with global llm_model override
        s_global = Settings(_env_file=None, groq_api_key="mock-key", llm_model="global-override-model")
        p_factory_global = create_llm_provider(settings=s_global, provider_name="groq")
        assert p_factory_global.model_name == "global-override-model"


def test_groq_receives_configured_max_tokens(monkeypatch):
    """Verify default (1536) and env-overridden llm_max_tokens reach Groq requests."""
    with patch("groq.Groq") as mock_groq_cls:
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "Jawaban mock"
        mock_choice.finish_reason = "stop"
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = None
        mock_client.chat.completions.create.return_value = mock_response

        default_settings = Settings(_env_file=None, groq_api_key="mock-key")
        provider_default = create_llm_provider(settings=default_settings, provider_name="groq")
        provider_default.generate_response("Pertanyaan uji")
        assert mock_client.chat.completions.create.call_args.kwargs["max_tokens"] == 1536

        monkeypatch.setenv("LLM_MAX_TOKENS", "2048")
        override_settings = Settings(_env_file=None, groq_api_key="mock-key")
        provider_override = create_llm_provider(settings=override_settings, provider_name="groq")
        provider_override.generate_response("Pertanyaan uji")
        assert mock_client.chat.completions.create.call_args.kwargs["max_tokens"] == 2048


# ---------------------------------------------------------------------------
# 7. Independence of Embedding and LLM Settings
# ---------------------------------------------------------------------------
def test_embedding_and_llm_settings_independence():
    """Verify LLM and embedding configurations operate independently."""
    settings = Settings(
        embedding_provider="openai",
        openai_embedding_model="text-embedding-3-small",
        llm_provider="groq",
        groq_llm_model="openai/gpt-oss-120b",
    )
    assert settings.embedding_provider == "openai"
    assert settings.llm_provider == "groq"
    assert settings.openai_embedding_model == "text-embedding-3-small"
    assert settings.groq_llm_model == "openai/gpt-oss-120b"


# ---------------------------------------------------------------------------
# 8. Optional Live API Tests (Skipped by default)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.getenv("RUN_LIVE_LLM_TESTS"),
    reason="Live LLM tests require RUN_LIVE_LLM_TESTS=1",
)
def test_live_gemini_generation():
    """Optional live test for Gemini generation with real API key."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        pytest.skip("GEMINI_API_KEY not set")
    provider = GeminiLLMProvider(api_key=key, model_name="gemini-3.8-flash")
    resp = provider.generate_response("Sebutkan 3 kata sambutan.")
    assert len(resp.text) > 0
    assert resp.provider_name == "gemini"
