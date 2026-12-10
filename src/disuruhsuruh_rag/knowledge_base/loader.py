"""Knowledge base JSON loader for Disuruhsuruh RAG."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, TypeVar, Union
from pydantic import BaseModel, ValidationError

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.knowledge_base.models import FAQEntry, KnowledgeDocument
from disuruhsuruh_rag.knowledge_base.validators import (
    KnowledgeBaseValidationError,
    validate_faq_collection,
    validate_knowledge_document_collection,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


class KnowledgeBaseLoadError(Exception):
    """Exception raised when loading or parsing knowledge base file fails."""
    pass


def _read_json_array(target_path: Path, item_label: str) -> List[Dict[str, Any]]:
    """Read a JSON file from target_path and validate it is a list of JSON objects."""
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
            f"Expected a JSON array of {item_label} objects, got {type(raw_data).__name__}."
        )

    items: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise KnowledgeBaseLoadError(
                f"Invalid entry at index {idx} in '{target_path}': "
                f"expected JSON object (dict), got {type(item).__name__}."
            )
        items.append(item)

    return items


def _validate_entries(
    raw_items: List[Dict[str, Any]],
    model_cls: Type[ModelT],
    entry_label: str,
) -> List[ModelT]:
    """Validate raw JSON objects against a Pydantic model, raising KnowledgeBaseLoadError on failure."""
    validated: List[ModelT] = []
    for idx, item in enumerate(raw_items):
        try:
            validated.append(model_cls(**item))
        except ValidationError as e:
            item_id = item.get("id", f"index {idx}")
            error_details = []
            for err in e.errors():
                loc = " -> ".join(str(loc_item) for loc_item in err["loc"])
                msg = err["msg"]
                error_details.append(f"Field '{loc}': {msg}")
            formatted_errors = "; ".join(error_details)
            raise KnowledgeBaseLoadError(
                f"Validation failed for {entry_label} '{item_id}' at index {idx}: {formatted_errors}"
            ) from e
    return validated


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

    raw_items = _read_json_array(target_path, item_label="FAQ")
    validated_entries = _validate_entries(raw_items, FAQEntry, entry_label="FAQ entry")
    warnings = validate_faq_collection(validated_entries)
    return validated_entries, warnings


def load_knowledge_documents(path: Union[Path, str]) -> List[KnowledgeDocument]:
    """Load, parse, and validate structured KnowledgeDocument entries from a JSON file.

    Args:
        path: Path to the structured knowledge document JSON file.

    Returns:
        List of validated KnowledgeDocument objects in original file order.
        Returns an empty list when the JSON array is empty.

    Raises:
        KnowledgeBaseLoadError: If file not found, unreadable, invalid JSON syntax,
                                incorrect top-level structure, or entry schema validation fails.
        KnowledgeBaseValidationError: If duplicate document IDs are detected.
    """
    target_path = Path(path)
    raw_items = _read_json_array(target_path, item_label="knowledge document")
    if not raw_items:
        return []

    validated_docs = _validate_entries(
        raw_items,
        KnowledgeDocument,
        entry_label="knowledge document",
    )
    validate_knowledge_document_collection(validated_docs)
    return validated_docs


def load_knowledge_documents_from_paths(
    paths: Sequence[Union[Path, str]],
) -> List[KnowledgeDocument]:
    """Load, combine, and validate KnowledgeDocument entries across multiple JSON files.

    Preserves the input file order and document order within each file, while enforcing
    global ID uniqueness across all loaded files.

    Args:
        paths: Sequence of paths to structured knowledge document JSON files.

    Returns:
        Combined list of validated KnowledgeDocument objects. Returns [] when paths is empty.

    Raises:
        KnowledgeBaseLoadError: If paths is a single str/Path instead of a sequence, or any
                                file fails loading or schema validation.
        KnowledgeBaseValidationError: If duplicate document IDs exist within or across files.
    """
    if isinstance(paths, (str, Path)):
        raise KnowledgeBaseLoadError(
            "paths must be a sequence of file paths, not a single string or Path."
        )

    if not paths:
        return []

    combined_docs: List[KnowledgeDocument] = []
    for path in paths:
        combined_docs.extend(load_knowledge_documents(path))

    validate_knowledge_document_collection(combined_docs)
    return combined_docs
