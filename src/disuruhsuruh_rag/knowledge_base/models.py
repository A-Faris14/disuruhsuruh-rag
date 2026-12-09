"""Pydantic data models for knowledge base entries."""

from typing import List, Literal
from pydantic import BaseModel, Field, field_validator


def _validate_non_empty_trimmed_string(v: object, field_name: str) -> str:
    """Ensure a field value is a non-empty, trimmed string."""
    if not isinstance(v, str):
        raise ValueError(f"Field '{field_name}' must be a string")
    trimmed = v.strip()
    if not trimmed:
        raise ValueError(f"Field '{field_name}' cannot be empty or whitespace only")
    return trimmed


def _validate_keywords_list(v: object) -> List[str]:
    """Ensure keywords is a list of non-empty trimmed strings."""
    if not isinstance(v, list):
        raise ValueError("Field 'keywords' must be a list of strings")
    cleaned_keywords: List[str] = []
    for idx, item in enumerate(v):
        if not isinstance(item, str):
            raise ValueError(f"Keyword at index {idx} must be a string, got {type(item).__name__}")
        trimmed = item.strip()
        if not trimmed:
            raise ValueError(f"Keyword at index {idx} cannot be empty or whitespace only")
        cleaned_keywords.append(trimmed)
    return cleaned_keywords


def _validate_positive_version(v: int) -> int:
    """Ensure version is a positive integer >= 1."""
    if v < 1:
        raise ValueError(f"Field 'version' must be a positive integer (>= 1), got {v}")
    return v


class FAQEntry(BaseModel):
    """Pydantic model representing a single validated FAQ entry."""

    id: str = Field(..., description="Unique identifier for the FAQ entry (e.g. FAQ001)")
    category: str = Field(..., description="Service or topic category")
    question: str = Field(..., description="Customer question text")
    answer: str = Field(..., description="Official/approved answer text")
    keywords: List[str] = Field(default_factory=list, description="List of relevant search keywords")
    source: str = Field(..., description="Data provenance (e.g. temporary_faq, official)")
    status: Literal["experimental", "official"] = Field(
        ..., description="Data status: experimental or official"
    )
    version: int = Field(..., description="Positive version integer")

    @field_validator("id", "category", "question", "answer", "source", mode="before")
    @classmethod
    def validate_non_empty_trimmed_string(cls, v: object, info) -> str:
        """Ensure string fields are strings, trimmed, and not empty."""
        return _validate_non_empty_trimmed_string(v, info.field_name)

    @field_validator("keywords", mode="before")
    @classmethod
    def validate_keywords(cls, v: object) -> List[str]:
        """Ensure keywords is a list of non-empty strings and trim them."""
        return _validate_keywords_list(v)

    @field_validator("version")
    @classmethod
    def validate_version_positive(cls, v: int) -> int:
        """Ensure version is a positive integer >= 1."""
        return _validate_positive_version(v)


class KnowledgeDocument(BaseModel):
    """Pydantic model representing a structured knowledge-base document unit."""

    id: str = Field(..., description="Stable unique document identifier (e.g. KB001)")
    title: str = Field(..., description="Descriptive document unit title")
    section: str = Field(..., description="Parent business knowledge section")
    category: str = Field(..., description="Service or topic category")
    content: str = Field(..., description="Self-contained prose/rule content")
    keywords: List[str] = Field(default_factory=list, description="List of relevant search keywords")
    source: str = Field(..., description="Data provenance (e.g. business_kb_v1)")
    domain: str = Field(..., description="Knowledge domain (e.g. business)")
    audience: str = Field(..., description="Intended audience (e.g. customer)")
    status: Literal["experimental", "official"] = Field(
        ..., description="Data status: experimental or official"
    )
    version: int = Field(..., description="Positive version integer")

    @field_validator(
        "id",
        "title",
        "section",
        "category",
        "content",
        "source",
        "domain",
        "audience",
        mode="before",
    )
    @classmethod
    def validate_non_empty_trimmed_string(cls, v: object, info) -> str:
        """Ensure required string fields are strings, trimmed, and not empty."""
        return _validate_non_empty_trimmed_string(v, info.field_name)

    @field_validator("keywords", mode="before")
    @classmethod
    def validate_keywords(cls, v: object) -> List[str]:
        """Ensure keywords is a list of non-empty strings and trim them."""
        return _validate_keywords_list(v)

    @field_validator("version")
    @classmethod
    def validate_version_positive(cls, v: int) -> int:
        """Ensure version is a positive integer >= 1."""
        return _validate_positive_version(v)
