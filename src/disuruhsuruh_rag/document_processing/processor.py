"""Document construction and batch processing logic for Disuruhsuruh RAG."""

from typing import List
from disuruhsuruh_rag.knowledge_base.models import FAQEntry
from disuruhsuruh_rag.document_processing.models import ProcessedDocument


def transform_faq_to_document(entry: FAQEntry) -> ProcessedDocument:
    """Transform a single validated FAQEntry into a ProcessedDocument.

    Document Text format:
        Pertanyaan: {question}

        Jawaban: {answer}

    Metadata mapping:
        - id -> faq_id
        - category -> category
        - source -> source
        - status -> status
        - version -> version

    Args:
        entry: Validated FAQEntry instance.

    Returns:
        ProcessedDocument instance ready for embedding and indexing.
    """
    formatted_text = f"Pertanyaan: {entry.question}\n\nJawaban: {entry.answer}"

    metadata = {
        "faq_id": entry.id,
        "category": entry.category,
        "source": entry.source,
        "status": entry.status,
        "version": entry.version,
    }

    # Document ID is stably derived directly from the FAQ entry ID
    return ProcessedDocument(
        id=entry.id,
        text=formatted_text,
        metadata=metadata,
    )


def process_faq_entries(entries: List[FAQEntry]) -> List[ProcessedDocument]:
    """Transform a collection of validated FAQEntry objects into ProcessedDocument objects.

    Requirements:
        - 1:1 mapping: each FAQ entry yields exactly one ProcessedDocument.
        - Preserves input order.
        - Preserves unique identifiers.
        - Returns empty list if given empty collection.

    Args:
        entries: List of validated FAQEntry instances.

    Returns:
        List of ProcessedDocument instances.
    """
    if not entries:
        return []

    return [transform_faq_to_document(entry) for entry in entries]
