"""Knowledge base JSON loader for Disuruhsuruh RAG."""

import json
from pathlib import Path
from typing import List, Optional, Tuple
from pydantic import ValidationError

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.knowledge_base.models import FAQEntry
from disuruhsuruh_rag.knowledge_base.validators import (
    KnowledgeBaseValidationError,
    validate_faq_collection,
)


class KnowledgeBaseLoadError(Exception):
    """Exception raised when loading or parsing knowledge base file fails."""
    pass


def load_knowledge_base(
    path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> Tuple[List[FAQEntry], List[str]]:
    """Load, parse, validate, and return FAQ collection from a JSON file.

    Args:
        path: Path to FAQ JSON file. If None, uses settings.knowledge_base_path.
        settings: Settings instance. If None, loaded via get_settings().

    Returns:
        A tuple of (List of validated FAQEntry objects, List of quality warning messages).

    Raises:
        KnowledgeBaseLoadError: If file not found, unreadable, invalid JSON syntax,
                                incorrect top-level structure, or individual entry schema failure.
        KnowledgeBaseValidationError: If collection-level integrity check fails (e.g. duplicate IDs).
    """
    if path is None:
        cfg = settings or get_settings()
        target_path = Path(cfg.knowledge_base_path)
    else:
        target_path = Path(path)

    if not target_path.exists():
        raise KnowledgeBaseLoadError(
            f"Knowledge base file not found at: {target_path.resolve()}"
        )

    if not target_path.is_file():
        raise KnowledgeBaseLoadError(
            f"Knowledge base path does not point to a valid file: {target_path.resolve()}"
        )

    try:
        content = target_path.read_text(encoding="utf-8")
    except Exception as e:
        raise KnowledgeBaseLoadError(
            f"Failed to read knowledge base file at {target_path.resolve()}: {e}"
        ) from e

    try:
        raw_data = json.loads(content)
    except json.JSONDecodeError as e:
        raise KnowledgeBaseLoadError(
            f"Invalid JSON syntax in '{target_path}': line {e.lineno}, column {e.colno}: {e.msg}"
        ) from e

    if not isinstance(raw_data, list):
        raise KnowledgeBaseLoadError(
            f"Incorrect top-level JSON structure in '{target_path}'. "
            f"Expected a JSON array of FAQ objects, got {type(raw_data).__name__}."
        )

    validated_entries: List[FAQEntry] = []
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise KnowledgeBaseLoadError(
                f"Invalid entry at index {idx} in '{target_path}': expected JSON object (dict), got {type(item).__name__}."
            )
        try:
            entry = FAQEntry(**item)
            validated_entries.append(entry)
        except ValidationError as e:
            item_id = item.get("id", f"index {idx}")
            error_details = []
            for err in e.errors():
                loc = " -> ".join(str(loc_item) for loc_item in err["loc"])
                msg = err["msg"]
                error_details.append(f"Field '{loc}': {msg}")
            formatted_errors = "; ".join(error_details)
            raise KnowledgeBaseLoadError(
                f"Validation failed for FAQ entry '{item_id}' at index {idx}: {formatted_errors}"
            ) from e

    warnings = validate_faq_collection(validated_entries)
    return validated_entries, warnings
