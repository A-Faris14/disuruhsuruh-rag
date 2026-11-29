"""Collection-level integrity validators and warnings for knowledge base."""

import logging
from typing import List, Set
from disuruhsuruh_rag.knowledge_base.models import FAQEntry

logger = logging.getLogger(__name__)


class KnowledgeBaseValidationError(Exception):
    """Exception raised when knowledge base data fails integrity checks."""
    pass


class KnowledgeBaseWarning(UserWarning):
    """Warning issued for non-fatal knowledge base quality issues."""
    pass


def validate_faq_collection(entries: List[FAQEntry]) -> List[str]:
    """Validate collection-level integrity rules and detect potential quality issues.

    Args:
        entries: List of validated FAQEntry objects.

    Returns:
        List of warning messages for potential quality issues (e.g. duplicate questions).

    Raises:
        KnowledgeBaseValidationError: If empty collection or duplicate IDs found.
    """
    if not entries:
        raise KnowledgeBaseValidationError(
            "Knowledge base collection is empty. At least one FAQ entry is required."
        )

    seen_ids: Set[str] = set()
    duplicate_ids: Set[str] = set()

    for entry in entries:
        if entry.id in seen_ids:
            duplicate_ids.add(entry.id)
        seen_ids.add(entry.id)

    if duplicate_ids:
        sorted_dupes = sorted(list(duplicate_ids))
        raise KnowledgeBaseValidationError(
            f"Duplicate FAQ ID(s) detected across knowledge base: {', '.join(sorted_dupes)}"
        )

    # Quality check for duplicate or very similar questions
    warnings: List[str] = []
    seen_questions: dict[str, str] = {}  # normalized question -> entry id

    for entry in entries:
        normalized_q = " ".join(entry.question.lower().split())
        if normalized_q in seen_questions:
            existing_id = seen_questions[normalized_q]
            msg = (
                f"Potential duplicate question detected between FAQ '{entry.id}' "
                f"and FAQ '{existing_id}': '{entry.question}'"
            )
            warnings.append(msg)
            logger.warning(msg)
        else:
            seen_questions[normalized_q] = entry.id

    return warnings
