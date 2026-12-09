"""Document construction and batch processing logic for Disuruhsuruh RAG."""

from typing import List, Set
from disuruhsuruh_rag.knowledge_base.models import FAQEntry, KnowledgeDocument
from disuruhsuruh_rag.knowledge_base.validators import KnowledgeBaseValidationError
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


def transform_knowledge_document_to_processed(document: KnowledgeDocument) -> ProcessedDocument:
    """Transform a single validated KnowledgeDocument into a ProcessedDocument.

    Document Text format (with optional keywords line when non-empty):
        Judul: {title}
        Bagian: {section}
        Kategori: {category}
        Kata kunci: {comma-separated keywords}

        {content}

    Args:
        document: Validated KnowledgeDocument instance.

    Returns:
        ProcessedDocument instance ready for embedding and indexing.
    """
    header_lines = [
        f"Judul: {document.title}",
        f"Bagian: {document.section}",
        f"Kategori: {document.category}",
    ]
    if document.keywords:
        header_lines.append(f"Kata kunci: {', '.join(document.keywords)}")

    formatted_text = "\n".join(header_lines) + f"\n\n{document.content}"

    metadata = {
        "document_id": document.id,
        "title": document.title,
        "section": document.section,
        "category": document.category,
        "domain": document.domain,
        "audience": document.audience,
        "source": document.source,
        "status": document.status,
        "version": document.version,
    }

    return ProcessedDocument(
        id=document.id,
        text=formatted_text,
        metadata=metadata,
    )


def process_knowledge_documents(documents: List[KnowledgeDocument]) -> List[ProcessedDocument]:
    """Transform a collection of validated KnowledgeDocument objects into ProcessedDocument objects.

    Requirements:
        - 1:1 mapping: each KnowledgeDocument yields exactly one ProcessedDocument.
        - Rejects duplicate document IDs with KnowledgeBaseValidationError.
        - Preserves input order.
        - Returns empty list if given empty collection (consistent with process_faq_entries).

    Args:
        documents: List of validated KnowledgeDocument instances.

    Returns:
        List of ProcessedDocument instances.

    Raises:
        KnowledgeBaseValidationError: If duplicate document IDs are detected.
    """
    if not documents:
        return []

    seen_ids: Set[str] = set()
    duplicate_ids: Set[str] = set()
    for doc in documents:
        if doc.id in seen_ids:
            duplicate_ids.add(doc.id)
        seen_ids.add(doc.id)

    if duplicate_ids:
        sorted_dupes = sorted(duplicate_ids)
        raise KnowledgeBaseValidationError(
            f"Duplicate knowledge document ID(s) detected: {', '.join(sorted_dupes)}"
        )

    return [transform_knowledge_document_to_processed(doc) for doc in documents]
