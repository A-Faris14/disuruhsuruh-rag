"""Isolated Bearer token authentication for API v1."""

import secrets
from typing import Optional
from fastapi import HTTPException, Request, status
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from disuruhsuruh_rag.config.settings import PROJECT_ROOT


class APIAuthSettings(BaseSettings):
    """API-only authentication settings isolated from CLI/RAG Settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_bearer_token: Optional[str] = Field(
        default=None,
        description="Bearer token required for protected API endpoints",
    )


def get_configured_bearer_token() -> Optional[str]:
    """Return the configured API Bearer token, or None if missing/empty."""
    raw_token = APIAuthSettings().api_bearer_token
    if not raw_token:
        return None
    cleaned = raw_token.strip()
    return cleaned if cleaned else None


def verify_bearer_token(request: Request) -> None:
    """Validate Authorization: Bearer <token> using constant-time comparison."""
    expected_token = get_configured_bearer_token()
    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    scheme, separator, provided_token = auth_header.partition(" ")
    if not separator or scheme.lower() != "bearer" or not provided_token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not secrets.compare_digest(
        provided_token.strip().encode("utf-8"),
        expected_token.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
