"""OpenAI LLM provider using the official openai SDK."""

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


class OpenAILLMProvider(AbstractLLMProvider):
    """LLM provider implementation for OpenAI models (e.g. GPT-4o-mini)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o-mini",
        default_temperature: float = 0.0,
        default_max_tokens: int = 512,
    ):
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "OpenAI API key is missing. Set OPENAI_API_KEY environment variable."
            )

        super().__init__(
            provider_name="openai",
            model_name=model_name,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )

        try:
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key.strip())
        except ImportError as e:
            raise LLMInitializationError(
                "openai package is not installed. Install via pip install openai",
                original_error=e,
            ) from e
        except Exception as e:
            raise LLMInitializationError(
                f"Failed to initialize OpenAI client: {e}",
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
                raise LLMEmptyResponseError("OpenAI API returned an empty choices list")

            first_choice = response.choices[0]
            message_obj = getattr(first_choice, "message", None)
            text = getattr(message_obj, "content", None) if message_obj else None

            if text is None or not text.strip():
                raise LLMEmptyResponseError("OpenAI API returned an empty or whitespace-only response")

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
                from openai import (
                    AuthenticationError,
                    RateLimitError,
                    APIConnectionError,
                    BadRequestError,
                )

                if isinstance(e, AuthenticationError):
                    raise LLMAuthenticationError(f"OpenAI authentication failed: {e}", original_error=e) from e
                elif isinstance(e, RateLimitError):
                    raise LLMRateLimitError(f"OpenAI rate limit exceeded: {e}", original_error=e) from e
                elif isinstance(e, APIConnectionError):
                    raise LLMNetworkError(f"OpenAI network or connection error: {e}", original_error=e) from e
                elif isinstance(e, BadRequestError):
                    raise LLMInvalidParametersError(f"OpenAI bad request error: {e}", original_error=e) from e
            except ImportError:
                pass

            err_str = str(e)
            err_lower = err_str.lower()
            if any(code in err_lower for code in ["401", "403", "auth", "api_key", "permission"]):
                raise LLMAuthenticationError(f"OpenAI authentication failed: {err_str}", original_error=e) from e
            elif any(code in err_lower for code in ["429", "rate limit", "quota"]):
                raise LLMRateLimitError(f"OpenAI rate limit exceeded: {err_str}", original_error=e) from e
            elif any(code in err_lower for code in ["connection", "timeout", "timed out", "network"]):
                raise LLMNetworkError(f"OpenAI network error: {err_str}", original_error=e) from e
            elif "400" in err_lower or "bad request" in err_lower:
                raise LLMInvalidParametersError(f"OpenAI invalid parameters: {err_str}", original_error=e) from e
            else:
                raise LLMProviderError(f"OpenAI generation failed: {err_str}", original_error=e) from e
