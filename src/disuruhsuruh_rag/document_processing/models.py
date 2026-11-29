"""Data models for processed documents ready for vector indexing."""

from typing import Dict, Union
from pydantic import BaseModel, Field, field_validator

# Primitive types supported natively by vector databases (specifically ChromaDB metadata)
PrimitiveMetadataValue = Union[str, int, float, bool]


class ProcessedDocument(BaseModel):
    """Pydantic model representing a single document ready for embedding and indexing."""

    id: str = Field(..., description="Stable unique document identifier (derived from FAQ ID)")
    text: str = Field(..., description="Full text to be embedded (Question + Answer format)")
    metadata: Dict[str, PrimitiveMetadataValue] = Field(
        default_factory=dict,
        description="Structured metadata attributes (primitive types only)",
    )

    @field_validator("id", "text", mode="before")
    @classmethod
    def validate_non_empty_trimmed_string(cls, v: object, info) -> str:
        """Ensure string fields are strings, trimmed, and not empty."""
        if not isinstance(v, str):
            raise ValueError(f"Field '{info.field_name}' must be a string")
        trimmed = v.strip()
        if not trimmed:
            raise ValueError(f"Field '{info.field_name}' cannot be empty or whitespace only")
        return trimmed

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_metadata_primitives(cls, v: object) -> object:
        """Ensure metadata is a dict with non-empty string keys and strictly primitive values."""
        if not isinstance(v, dict):
            raise ValueError("Metadata must be a dictionary")
        for key, val in v.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"Metadata key must be a non-empty string, got {key!r}")
            # Ensure value is strictly str, int, float, or bool, not dict/list
            if not isinstance(val, (str, int, float, bool)):
                raise ValueError(
                    f"Metadata key '{key}' has unsupported type '{type(val).__name__}'. "
                    f"Only primitive types (str, int, float, bool) are permitted."
                )
        return v
