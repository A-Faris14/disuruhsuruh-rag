"""Context formatting utilities converting retrieved documents into structured LLM context."""

from typing import List, Optional
from disuruhsuruh_rag.retrieval.models import RetrievedDocument


def format_single_document(doc: RetrievedDocument) -> str:
    """Format a single RetrievedDocument into a clean context segment.

    Extracts FAQ ID, category, and text while avoiding leaking internal vector/distance artifacts.
    """
    faq_id = doc.metadata.get("faq_id") or doc.id or "UNKNOWN_ID"
    category = doc.metadata.get("category") or "umum"

    clean_text = doc.text.strip() if doc.text else "(Teks dokumen kosong)"

    return (
        f"[DOKUMEN {doc.rank}]\n"
        f"ID FAQ: {faq_id}\n"
        f"Kategori: {category}\n"
        f"Isi:\n{clean_text}"
    )


def build_context(documents: Optional[List[RetrievedDocument]]) -> str:
    """Build a unified, boundary-preserving context string from retrieved documents.

    Args:
        documents: List of RetrievedDocument instances or None.

    Returns:
        Structured context block preserving document boundaries.
    """
    if not documents:
        return "(Tidak ada dokumen referensi yang ditemukan dalam pangkalan pengetahuan.)"

    formatted_docs = [format_single_document(doc) for doc in documents]
    joined_docs = "\n\n---\n\n".join(formatted_docs)

    return (
        "=== DOKUMEN REFERENSI FAQ ===\n"
        f"{joined_docs}\n"
        "=== AKHIR DOKUMEN REFERENSI ==="
    )
