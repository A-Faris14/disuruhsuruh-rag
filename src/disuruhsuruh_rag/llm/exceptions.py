"""Exception hierarchy for the LLM subsystem."""

import re
from typing import Optional


def sanitize_sensitive_text(text: str) -> str:
    """Mask potential API keys or secrets in error messages."""
    if not text:
        return ""
    # Mask strings resembling API keys: sk-..., AIza..., gsk_..., AQ....
    sanitized = re.sub(r"(sk-[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", text)
    sanitized = re.sub(r"(AIza[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", sanitized)
    sanitized = re.sub(r"(gsk_[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", sanitized)
    sanitized = re.sub(r"(AQ\.[a-zA-Z0-9_-]{8})[a-zA-Z0-9_-]+", r"\1***", sanitized)
    return sanitized


class LLMError(Exception):
    """Base exception for all LLM operations."""

    def __init__(self, message: str, original_error: Optional[Exception] = None):
        clean_message = sanitize_sensitive_text(message)
        super().__init__(clean_message)
        self.original_error = original_error


class LLMConfigurationError(LLMError):
    """Raised when LLM provider configuration is missing, invalid, or unsupported."""
    pass


class LLMInitializationError(LLMError):
    """Raised when an LLM SDK client fails to initialize."""
    pass


class LLMAuthenticationError(LLMError):
    """Raised when LLM API authentication or authorization fails (e.g. 401, 403)."""
    pass


class LLMRateLimitError(LLMError):
    """Raised when LLM rate limits or quota are exceeded (e.g. 429)."""
    pass


class LLMNetworkError(LLMError):
    """Raised when network, connection, or timeout issues occur during LLM calls."""
    pass


class LLMUnavailableError(LLMError):
    """Raised when the LLM service is temporarily unavailable or overloaded (e.g. HTTP 503)."""
    pass


class LLMInvalidParametersError(LLMError):
    """Raised when input parameters (prompt, temperature, max_tokens) are invalid."""
    pass


class LLMEmptyResponseError(LLMError):
    """Raised when the LLM provider returns an empty or null response."""
    pass


class LLMProviderError(LLMError):
    """Raised when external LLM API execution encounters a general error."""
    pass
