"""Data models and protocol definitions for the LLM subsystem."""

from typing import Optional, Protocol, runtime_checkable
from pydantic import BaseModel, Field


class LLMMetadata(BaseModel):
    """Metadata describing an LLM provider's configuration and properties."""

    provider_name: str = Field(..., description="Provider identifier (gemini, groq, openai)")
    model_name: str = Field(..., description="Active LLM model identifier")
    default_temperature: float = Field(..., ge=0.0, le=2.0, description="Default sampling temperature")
    default_max_tokens: int = Field(..., gt=0, description="Default maximum tokens to generate")


class LLMResponse(BaseModel):
    """Structured response returned by all LLM providers."""

    text: str = Field(..., description="Generated text response")
    provider_name: str = Field(..., description="Provider identifier that generated the response")
    model_name: str = Field(..., description="Model identifier that generated the response")
    input_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Prompt / input token count if provided by provider API",
    )
    output_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Completion / output token count if provided by provider API",
    )
    total_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Total token count if provided by provider API",
    )
    duration_seconds: float = Field(
        ...,
        ge=0.0,
        description="Duration of generation request in seconds",
    )
    finish_reason: Optional[str] = Field(
        default=None,
        description="Reason generation finished (e.g. stop, length, etc.) if provided",
    )


@runtime_checkable
class BaseLLMProvider(Protocol):
    """Common protocol that all LLM providers must implement."""

    @property
    def provider_name(self) -> str:
        """Name of the LLM provider."""
        ...

    @property
    def model_name(self) -> str:
        """Name of the underlying LLM model."""
        ...

    def get_info(self) -> LLMMetadata:
        """Return structured metadata describing provider and active model."""
        ...

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Generate a text response from the model.

        Args:
            prompt: User message or prompt string.
            system_instruction: Optional system instruction / persona / context.
            temperature: Optional generation temperature overriding provider default.
            max_tokens: Optional maximum output tokens overriding provider default.

        Returns:
            LLMResponse containing text, metadata, usage stats, and duration.

        Raises:
            LLMInvalidParametersError: If prompt is empty or parameters are invalid.
            LLMEmptyResponseError: If provider returns empty text.
            LLMAuthenticationError: If API credentials fail.
            LLMRateLimitError: If rate limit or quota is exceeded.
            LLMNetworkError: If network connection fails or times out.
            LLMProviderError: If external LLM API execution fails.
        """
        ...
