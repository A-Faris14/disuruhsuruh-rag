"""Abstract base class and parameter validation for LLM providers."""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
from disuruhsuruh_rag.llm.exceptions import LLMInvalidParametersError
from disuruhsuruh_rag.llm.models import BaseLLMProvider, LLMMetadata, LLMResponse


class AbstractLLMProvider(ABC, BaseLLMProvider):
    """Abstract base class providing parameter validation and interface enforcement."""

    def __init__(
        self,
        provider_name: str,
        model_name: str,
        default_temperature: float = 0.0,
        default_max_tokens: int = 512,
    ):
        self._provider_name = provider_name
        self._model_name = model_name
        self._default_temperature = float(default_temperature)
        self._default_max_tokens = int(default_max_tokens)

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def default_temperature(self) -> float:
        return self._default_temperature

    @property
    def default_max_tokens(self) -> int:
        return self._default_max_tokens

    def get_info(self) -> LLMMetadata:
        """Return structured metadata describing provider configuration."""
        return LLMMetadata(
            provider_name=self.provider_name,
            model_name=self.model_name,
            default_temperature=self.default_temperature,
            default_max_tokens=self.default_max_tokens,
        )

    def validate_prompt(self, prompt: str) -> str:
        """Validate user prompt text."""
        if not isinstance(prompt, str):
            raise LLMInvalidParametersError(
                f"Prompt must be a string, got {type(prompt).__name__}"
            )
        cleaned = prompt.strip()
        if not cleaned:
            raise LLMInvalidParametersError("Prompt cannot be empty or whitespace only")
        return cleaned

    def validate_system_instruction(
        self, system_instruction: Optional[str]
    ) -> Optional[str]:
        """Validate and clean optional system instructions."""
        if system_instruction is None:
            return None
        if not isinstance(system_instruction, str):
            raise LLMInvalidParametersError(
                f"System instruction must be a string, got {type(system_instruction).__name__}"
            )
        cleaned = system_instruction.strip()
        return cleaned if cleaned else None

    def resolve_parameters(
        self,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[float, int]:
        """Validate and resolve effective temperature and max_tokens values."""
        eff_temp = self._default_temperature if temperature is None else temperature
        if not isinstance(eff_temp, (int, float)):
            raise LLMInvalidParametersError(
                f"Temperature must be numeric, got {type(eff_temp).__name__}"
            )
        eff_temp = float(eff_temp)
        if eff_temp < 0.0 or eff_temp > 2.0:
            raise LLMInvalidParametersError(
                f"Temperature must be between 0.0 and 2.0, got {eff_temp}"
            )

        eff_tokens = self._default_max_tokens if max_tokens is None else max_tokens
        if not isinstance(eff_tokens, int) or isinstance(eff_tokens, bool):
            raise LLMInvalidParametersError(
                f"Max tokens must be an integer, got {type(eff_tokens).__name__}"
            )
        if eff_tokens <= 0:
            raise LLMInvalidParametersError(
                f"Max tokens must be positive (> 0), got {eff_tokens}"
            )

        return eff_temp, eff_tokens

    @abstractmethod
    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Generate response text from model."""
        ...
