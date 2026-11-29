"""Google Gemini LLM provider using the official google-genai SDK."""

import logging
import time
from typing import Any, Optional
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
    LLMUnavailableError,
)
from disuruhsuruh_rag.llm.models import LLMResponse

logger = logging.getLogger(__name__)


class GeminiLLMProvider(AbstractLLMProvider):
    """LLM provider implementation for Google Gemini models."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.8-flash",
        default_temperature: float = 0.0,
        default_max_tokens: int = 512,
        http_options: Optional[Any] = None,
    ):
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY environment variable."
            )

        super().__init__(
            provider_name="gemini",
            model_name=model_name,
            default_temperature=default_temperature,
            default_max_tokens=default_max_tokens,
        )

        try:
            from google import genai
            from google.genai import types

            self._types = types
            if http_options is None:
                retry_options = types.HttpRetryOptions(
                    attempts=3,
                    initial_delay=1.0,
                    max_delay=4.0,
                    exp_base=2.0,
                    jitter=1.0,
                    http_status_codes=[408, 429, 500, 502, 503, 504],
                )
                http_options = types.HttpOptions(retry_options=retry_options)
            self._http_options = http_options
            self._client = genai.Client(api_key=api_key.strip(), http_options=self._http_options)
        except ImportError as e:
            raise LLMInitializationError(
                "google-genai package is not installed. Install via pip install google-genai",
                original_error=e,
            ) from e
        except Exception as e:
            raise LLMInitializationError(
                f"Failed to initialize Gemini client: {e}",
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

        config_kwargs = {
            "temperature": eff_temp,
            "max_output_tokens": eff_tokens,
        }
        if cleaned_sys:
            config_kwargs["system_instruction"] = cleaned_sys

        config = self._types.GenerateContentConfig(**config_kwargs)

        start_time = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=cleaned_prompt,
                config=config,
            )
            duration = max(0.0, time.perf_counter() - start_time)

            if response is None:
                raise LLMEmptyResponseError("Gemini API returned None response")

            text = response.text
            if text is None:
                # Check if text is present in candidate parts
                if hasattr(response, "candidates") and response.candidates:
                    first_candidate = response.candidates[0]
                    if (
                        hasattr(first_candidate, "content")
                        and first_candidate.content
                        and hasattr(first_candidate.content, "parts")
                        and first_candidate.content.parts
                    ):
                        parts_text = "".join(
                            getattr(p, "text", "") for p in first_candidate.content.parts
                        )
                        text = parts_text if parts_text else None

            if text is None or not text.strip():
                raise LLMEmptyResponseError("Gemini API returned an empty or whitespace-only response")

            input_tokens = None
            output_tokens = None
            total_tokens = None
            if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
                um = response.usage_metadata
                input_tokens = getattr(um, "prompt_token_count", None)
                output_tokens = getattr(um, "candidates_token_count", None)
                total_tokens = getattr(um, "total_token_count", None)

            finish_reason = None
            if hasattr(response, "candidates") and response.candidates:
                first_cand = response.candidates[0]
                raw_fr = getattr(first_cand, "finish_reason", None)
                if raw_fr is not None:
                    finish_reason = getattr(raw_fr, "name", str(raw_fr))

            return LLMResponse(
                text=text.strip(),
                provider_name=self.provider_name,
                model_name=self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                duration_seconds=round(duration, 4),
                finish_reason=finish_reason,
            )

        except (
            LLMEmptyResponseError,
            LLMInvalidParametersError,
            LLMConfigurationError,
            LLMAuthenticationError,
            LLMRateLimitError,
            LLMUnavailableError,
            LLMNetworkError,
            LLMProviderError,
        ):
            raise
        except Exception as e:
            err_str = str(e)
            err_lower = err_str.lower()
            if getattr(e, "code", None) == 503 or "503" in err_lower or "unavailable" in err_lower:
                raise LLMUnavailableError(
                    f"Gemini service temporarily unavailable: {err_str}",
                    original_error=e,
                ) from e
            elif any(code in err_lower for code in ["401", "403", "api_key_invalid", "permission_denied", "unauthenticated"]):
                raise LLMAuthenticationError(
                    f"Gemini authentication failed: {err_str}",
                    original_error=e,
                ) from e
            elif any(code in err_lower for code in ["429", "resource_exhausted", "quota", "rate limit"]):
                raise LLMRateLimitError(
                    f"Gemini rate limit or quota exceeded: {err_str}",
                    original_error=e,
                ) from e
            elif any(code in err_lower for code in ["connection", "timeout", "timed out", "dns", "network"]):
                raise LLMNetworkError(
                    f"Gemini network or connection error: {err_str}",
                    original_error=e,
                ) from e
            elif "invalid_argument" in err_lower or "400" in err_lower:
                raise LLMInvalidParametersError(
                    f"Gemini invalid parameters error: {err_str}",
                    original_error=e,
                ) from e
            else:
                raise LLMProviderError(
                    f"Gemini generation failed: {err_str}",
                    original_error=e,
                ) from e
