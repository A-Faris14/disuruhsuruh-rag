"""Groq LLM provider using the official groq SDK."""

import logging
import time
from typing import Optional
from disuruhsuruh_rag.llm.base import AbstractLLMProvider
from disuruhsuruh_rag.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMInitializationError,
    LLMInvalidParametersError,
    LLMNetworkError,
    LLMProviderError,
    LLMRateLimitError,
)
from disuruhsuruh_rag.llm.models import LLMResponse

logger = logging.getLogger(__name__)


class GroqLLMProvider(AbstractLLMProvider):
    """LLM provider implementation for Groq models (e.g. openai/gpt-oss-120b)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "openai/gpt-oss-120b",
        default_temperature: float = 0.0,
        default_max_tokens: int = 512,
    ):
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "Groq API key is missing. Set GROQ_API_KEY environment variable."
            )

        super().__init__(
            provider_name="groq",
            model_name=model_name,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )

        try:
            from groq import Groq

            self._client = Groq(api_key=api_key.strip())
        except ImportError as e:
            raise LLMInitializationError(
                "groq package is not installed. Install via pip install groq",
                original_error=e,
            ) from e
        except Exception as e:
            raise LLMInitializationError(
                f"Failed to initialize Groq client: {e}",
                original_error=e,
            ) from e

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        cleaned_prompt = self.validate_prompt(prompt)
        cleaned_sys = self.validate_system_instruction(system_instruction)
        eff_temp, eff_tokens = self.resolve_parameters(temperature, max_tokens)

        messages = []
        if cleaned_sys:
            messages.append({"role": "system", "content": cleaned_sys})
        messages.append({"role": "user", "content": cleaned_prompt})

        start_time = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=eff_temp,
                max_tokens=eff_tokens,
            )
            duration = max(0.0, time.perf_counter() - start_time)

            if response is None or not getattr(response, "choices", None):
                raise LLMEmptyResponseError("Groq API returned an empty choices list")

            first_choice = response.choices[0]
            message_obj = getattr(first_choice, "message", None)
            text = getattr(message_obj, "content", None) if message_obj else None

            if text is None or not text.strip():
                raise LLMEmptyResponseError("Groq API returned an empty or whitespace-only response")

            input_tokens = None
            output_tokens = None
            total_tokens = None
            if hasattr(response, "usage") and response.usage is not None:
                u = response.usage
                input_tokens = getattr(u, "prompt_tokens", None)
                output_tokens = getattr(u, "completion_tokens", None)
                total_tokens = getattr(u, "total_tokens", None)

            finish_reason = getattr(first_choice, "finish_reason", None)

            return LLMResponse(
                text=text.strip(),
                provider_name=self.provider_name,
                model_name=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                duration_seconds=round(duration, 4),
                finish_reason=str(finish_reason) if finish_reason is not None else None,
            )

        except (
            LLMEmptyResponseError,
            LLMInvalidParametersError,
            LLMConfigurationError,
            LLMAuthenticationError,
            LLMRateLimitError,
            LLMNetworkError,
            LLMProviderError,
        ):
            raise
        except Exception as e:
            try:
                from groq import (
                    AuthenticationError,
                    RateLimitError,
                    APIConnectionError,
                    BadRequestError,
                )

                if isinstance(e, AuthenticationError):
                    raise LLMAuthenticationError(f"Groq authentication failed: {e}", original_error=e) from e
                elif isinstance(e, RateLimitError):
                    raise LLMRateLimitError(f"Groq rate limit exceeded: {e}", original_error=e) from e
                elif isinstance(e, APIConnectionError):
                    raise LLMNetworkError(f"Groq network or connection error: {e}", original_error=e) from e
                elif isinstance(e, BadRequestError):
                    raise LLMInvalidParametersError(f"Groq bad request error: {e}", original_error=e) from e
            except ImportError:
                pass

            err_str = str(e)
            err_lower = err_str.lower()
            if any(code in err_lower for code in ["401", "403", "auth", "api_key", "permission"]):
                raise LLMAuthenticationError(f"Groq authentication failed: {err_str}", original_error=e) from e
            elif any(code in err_lower for code in ["429", "rate limit", "quota"]):
                raise LLMRateLimitError(f"Groq rate limit exceeded: {err_str}", original_error=e) from e
            elif any(code in err_lower for code in ["connection", "timeout", "timed out", "network"]):
                raise LLMNetworkError(f"Groq network error: {err_str}", original_error=e) from e
            elif "400" in err_lower or "bad request" in err_lower:
                raise LLMInvalidParametersError(f"Groq invalid parameters: {err_str}", original_error=e) from e
            else:
                raise LLMProviderError(f"Groq generation failed: {err_str}", original_error=e) from e
