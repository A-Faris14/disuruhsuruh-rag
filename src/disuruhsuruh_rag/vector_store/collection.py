"""ChromaDB collection management and naming strategy with collision prevention."""

import hashlib
import re
from typing import Dict, Optional
from disuruhsuruh_rag.vector_store.models import (
    CollectionConfigurationError,
    VectorDimensionMismatchError,
)

# Explicitly enforced HNSW distance space
COSINE_DISTANCE_METRIC = "cosine"
MAX_COLLECTION_NAME_LENGTH = 63
MIN_COLLECTION_NAME_LENGTH = 3


def generate_collection_name(
    provider_name: str,
    model_name: str,
    dimensions: int,
    prefix: str = "disuruhsuruh",
) -> str:
    """Generate a deterministic, collision-resistant, and valid ChromaDB collection name.

    ChromaDB collection naming requirements:
    - 3-63 characters
    - Starts and ends with an alphanumeric character
    - Contains only alphanumeric characters, underscores, or hyphens
    - No two consecutive periods

    Collision-prevention strategy:
    - A deterministic SHA-256 hash (8 hex chars) is computed from the exact identity
      tuple: (provider_name.strip().lower(), model_name.strip(), int(dimensions)).
    - The name incorporates prefix, sanitized provider, sanitized model, dimensions,
      and strictly preserves the 8-character hash suffix.
    - If truncation is necessary to fit the 63-character limit, only the middle model portion
      is truncated, preserving prefix, provider, dimensions, and the hash suffix.

    Args:
        provider_name: e.g. "gemini", "openai", "bge_m3"
        model_name: e.g. "gemini-embedding-001", "text-embedding-3-small", "BAAI/bge-m3"
        dimensions: e.g. 3072, 1536, 1024
        prefix: Namespace prefix (default: "disuruhsuruh")

    Returns:
        A sanitized collection name string complying with 3-63 character limit.
    """
    clean_provider = provider_name.strip().lower()
    clean_model = model_name.strip()
    dim_int = int(dimensions)

    # Compute deterministic identity hash from exact raw configuration
    identity_str = f"{clean_provider}|{clean_model}|{dim_int}"
    hash_suffix = hashlib.sha256(identity_str.encode("utf-8")).hexdigest()[:8]

    # Sanitize prefix, provider, and model for readability
    sanitized_prefix = re.sub(r"[^a-zA-Z0-9]+", "_", prefix.strip().lower()).strip("_") or "col"
    sanitized_provider = re.sub(r"[^a-zA-Z0-9]+", "_", clean_provider).strip("_")
    sanitized_model = re.sub(r"[^a-zA-Z0-9]+", "_", clean_model.lower()).strip("_")

    if sanitized_model.startswith("baai_"):
        sanitized_model = sanitized_model[5:]

    # Base format: {prefix}_{provider}_{model}_{dimensions}_{hash}
    fixed_suffix = f"_{dim_int}_{hash_suffix}"
    fixed_prefix = f"{sanitized_prefix}_{sanitized_provider}_"

    max_allowed_len = MAX_COLLECTION_NAME_LENGTH
    reserved_len = len(fixed_prefix) + len(fixed_suffix)

    if reserved_len + len(sanitized_model) <= max_allowed_len:
        name = f"{fixed_prefix}{sanitized_model}{fixed_suffix}"
    else:
        available_model_len = max(max_allowed_len - reserved_len, 3)
        truncated_model = sanitized_model[:available_model_len].rstrip("_")
        name = f"{fixed_prefix}{truncated_model}{fixed_suffix}"

    name = re.sub(r"_+", "_", name).strip("_")

    if len(name) > MAX_COLLECTION_NAME_LENGTH:
        name = name[:MAX_COLLECTION_NAME_LENGTH].rstrip("_")

    return name


def generate_temporary_collection_name(
    target_name: str,
    tag: str,
    purpose: str = "tmp",
) -> str:
    """Generate a safe, unique temporary/backup collection name conforming to ChromaDB limits.

    Ensures the resulting collection name:
    - Never exceeds 63 characters, even if target_name is already 63 characters.
    - Starts and ends with an alphanumeric character.
    - Contains only alphanumeric characters and underscores.
    - Unconditionally preserves the full uniqueness tag and purpose prefix.

    Format:
        {truncated_base}_{purpose}_{sanitized_tag}

    Args:
        target_name: The base active collection name (up to 63 chars).
        tag: Unique identifier string (e.g. hex uuid or token).
        purpose: Role identifier, e.g. "tmp" for staging, "bak" for backup.

    Returns:
        A valid ChromaDB collection name of length <= 63.
    """
    clean_purpose = re.sub(r"[^a-zA-Z0-9]+", "", purpose.strip().lower()) or "tmp"
    clean_tag = re.sub(r"[^a-zA-Z0-9]+", "", tag.strip().lower()) or "1"
    
    # Restrict tag to reasonable max length (e.g. 12 chars) while ensuring it stays non-empty
    clean_tag = clean_tag[:12]

    # Required suffix: e.g. "_tmp_a1b2c3d4" or "_bak_a1b2c3d4"
    suffix = f"_{clean_purpose}_{clean_tag}"
    max_base_len = MAX_COLLECTION_NAME_LENGTH - len(suffix)

    # Sanitize base from target_name
    sanitized_base = re.sub(r"[^a-zA-Z0-9]+", "_", target_name.strip()).strip("_")
    truncated_base = sanitized_base[:max_base_len].rstrip("_")

    # If base became too short or empty, provide a minimal fallback prefix
    if len(truncated_base) < 3:
        truncated_base = "col"

    final_name = f"{truncated_base}{suffix}"
    final_name = re.sub(r"_+", "_", final_name).strip("_")

    # Final length check safety
    if len(final_name) > MAX_COLLECTION_NAME_LENGTH:
        final_name = final_name[:MAX_COLLECTION_NAME_LENGTH].rstrip("_")

    return final_name


def validate_collection_compatibility(
    collection: object,
    expected_dimensions: int,
    expected_metric: str = COSINE_DISTANCE_METRIC,
) -> None:
    """Verify that an existing ChromaDB collection uses the expected distance metric and dimension metadata.

    Args:
        collection: ChromaDB Collection object
        expected_dimensions: Required embedding dimension
        expected_metric: Expected distance metric ('cosine')

    Raises:
        CollectionConfigurationError: If distance metric or dimension metadata is incompatible.
    """
    metadata: Dict[str, object] = getattr(collection, "metadata", {}) or {}
    space = metadata.get("hnsw:space")

    if space is not None and space != expected_metric:
        raise CollectionConfigurationError(
            f"Collection '{getattr(collection, 'name', 'unknown')}' has incompatible distance metric: "
            f"expected '{expected_metric}', found '{space}'."
        )

    # Check dimension tag in metadata if present
    stored_dim = metadata.get("embedding_dimensions")
    if stored_dim is not None and int(stored_dim) != expected_dimensions:
        raise VectorDimensionMismatchError(
            f"Collection '{getattr(collection, 'name', 'unknown')}' dimension mismatch: "
            f"expected {expected_dimensions}, but collection is configured for {stored_dim}."
        )
