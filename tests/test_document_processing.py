"""Comprehensive tests for document processing subsystem."""

import pytest
from disuruhsuruh_rag.knowledge_base.models import FAQEntry
from disuruhsuruh_rag.knowledge_base.loader import load_knowledge_base
from disuruhsuruh_rag.document_processing.models import ProcessedDocument
from disuruhsuruh_rag.document_processing.processor import (
    transform_faq_to_document,
    process_faq_entries,
)


@pytest.fixture
def sample_faq_entry() -> FAQEntry:
    return FAQEntry(
        id="FAQ001",
        category="umum",
        question="Apa saja layanan yang tersedia?",
        answer="Disuruhsuruh menyediakan layanan antar barang, titip beli, dan bersih-bersih.",
        keywords=["layanan", "jasa", "antar barang", "titip beli"],
        source="temporary_faq",
        status="experimental",
        version=1,
    )


# ---------------------------------------------------------------------------
# 1. Correct transformation of one FAQ
# ---------------------------------------------------------------------------
def test_transform_single_faq(sample_faq_entry):
    doc = transform_faq_to_document(sample_faq_entry)
    assert isinstance(doc, ProcessedDocument)
    assert doc.id == "FAQ001"
    assert "Pertanyaan: Apa saja layanan yang tersedia?" in doc.text
    assert "Jawaban: Disuruhsuruh menyediakan layanan antar barang, titip beli, dan bersih-bersih." in doc.text


# ---------------------------------------------------------------------------
# 2. Correct question and answer formatting
# ---------------------------------------------------------------------------
def test_question_answer_exact_formatting(sample_faq_entry):
    doc = transform_faq_to_document(sample_faq_entry)
    expected_text = (
        "Pertanyaan: Apa saja layanan yang tersedia?\n\n"
        "Jawaban: Disuruhsuruh menyediakan layanan antar barang, titip beli, dan bersih-bersih."
    )
    assert doc.text == expected_text


# ---------------------------------------------------------------------------
# 3. Metadata mapping
# ---------------------------------------------------------------------------
def test_metadata_mapping(sample_faq_entry):
    doc = transform_faq_to_document(sample_faq_entry)
    expected_metadata = {
        "faq_id": "FAQ001",
        "category": "umum",
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    assert doc.metadata == expected_metadata


# ---------------------------------------------------------------------------
# 4. Keywords excluded from document text
# ---------------------------------------------------------------------------
def test_keywords_excluded_from_document_text():
    entry = FAQEntry(
        id="FAQ999",
        category="khusus",
        question="Pertanyaan unik?",
        answer="Jawaban unik.",
        keywords=["keyword_rahasia_1", "keyword_rahasia_2"],
        source="test_source",
        status="experimental",
        version=1,
    )
    doc = transform_faq_to_document(entry)
    assert "keyword_rahasia_1" not in doc.text
    assert "keyword_rahasia_2" not in doc.text
    assert "keywords" not in doc.metadata


# ---------------------------------------------------------------------------
# 5. Metadata excluded from document text
# ---------------------------------------------------------------------------
def test_metadata_excluded_from_document_text(sample_faq_entry):
    doc = transform_faq_to_document(sample_faq_entry)
    # Metadata keys should not appear as labels in text
    assert "faq_id" not in doc.text
    assert "category" not in doc.text
    assert "source" not in doc.text
    assert "temporary_faq" not in doc.text
    assert "version" not in doc.text


# ---------------------------------------------------------------------------
# 6. Indonesian characters and punctuation preserved
# ---------------------------------------------------------------------------
def test_indonesian_characters_and_punctuation_preserved():
    entry = FAQEntry(
        id="FAQ010",
        category="layanan",
        question="Apakah bisa antar-jemput barang pecah-belah (misal: gelas & piring)?",
        answer="Bisa! Harap dikemas dengan aman, berikan tanda 'fragile / mudah pecah', ya.",
        keywords=["pecah belah"],
        source="test",
        status="experimental",
        version=2,
    )
    doc = transform_faq_to_document(entry)
    assert "antar-jemput" in doc.text
    assert "pecah-belah (misal: gelas & piring)?" in doc.text
    assert "Bisa! Harap dikemas dengan aman, berikan tanda 'fragile / mudah pecah', ya." in doc.text


# ---------------------------------------------------------------------------
# 7. Batch processing of multiple FAQ entries
# ---------------------------------------------------------------------------
def test_batch_processing_multiple_entries(sample_faq_entry):
    entry2 = FAQEntry(
        id="FAQ002",
        category="antar_barang",
        question="Bagaimana cara kirim paket?",
        answer="Hubungi admin kami.",
        keywords=["kurir"],
        source="temporary_faq",
        status="experimental",
        version=1,
    )
    docs = process_faq_entries([sample_faq_entry, entry2])
    assert len(docs) == 2
    assert isinstance(docs[0], ProcessedDocument)
    assert isinstance(docs[1], ProcessedDocument)
    assert docs[0].id == "FAQ001"
    assert docs[1].id == "FAQ002"


# ---------------------------------------------------------------------------
# 8. Input ordering preserved
# ---------------------------------------------------------------------------
def test_input_ordering_preserved():
    ids = ["FAQ003", "FAQ001", "FAQ002", "FAQ005"]
    entries = [
        FAQEntry(
            id=faq_id,
            category="cat",
            question=f"Pertanyaan {faq_id}?",
            answer=f"Jawaban {faq_id}.",
            keywords=[],
            source="test",
            status="experimental",
            version=1,
        )
        for faq_id in ids
    ]
    docs = process_faq_entries(entries)
    result_ids = [doc.id for doc in docs]
    assert result_ids == ids


# ---------------------------------------------------------------------------
# 9. One FAQ produces exactly one document
# ---------------------------------------------------------------------------
def test_one_faq_produces_exactly_one_document():
    entries = [
        FAQEntry(
            id=f"FAQ{i:03d}",
            category="cat",
            question=f"Pertanyaan {i}?",
            answer=f"Jawaban {i}.",
            keywords=[],
            source="test",
            status="experimental",
            version=1,
        )
        for i in range(1, 6)
    ]
    docs = process_faq_entries(entries)
    assert len(docs) == 5
    assert len({d.id for d in docs}) == 5


# ---------------------------------------------------------------------------
# 10. Empty collection behavior
# ---------------------------------------------------------------------------
def test_empty_collection_returns_empty_list():
    docs = process_faq_entries([])
    assert docs == []


# ---------------------------------------------------------------------------
# 11. Stable document identifiers
# ---------------------------------------------------------------------------
def test_stable_document_identifiers(sample_faq_entry):
    doc1 = transform_faq_to_document(sample_faq_entry)
    doc2 = transform_faq_to_document(sample_faq_entry)
    assert doc1.id == doc2.id == sample_faq_entry.id


# ---------------------------------------------------------------------------
# 12. Processed metadata contains only supported primitive types
# ---------------------------------------------------------------------------
def test_metadata_contains_only_primitive_types(sample_faq_entry):
    doc = transform_faq_to_document(sample_faq_entry)
    for key, value in doc.metadata.items():
        assert isinstance(key, str)
        assert isinstance(value, (str, int, float, bool)), (
            f"Metadata key '{key}' has non-primitive type: {type(value)}"
        )


def test_processed_document_rejects_nested_metadata():
    with pytest.raises(ValueError) as excinfo:
        ProcessedDocument(
            id="DOC001",
            text="Pertanyaan: Q\n\nJawaban: A",
            metadata={"nested": {"invalid": True}},  # dict not allowed
        )
    assert "Only primitive types" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 13. Integration test with Part 2 loader and dataset
# ---------------------------------------------------------------------------
def test_integration_with_part2_knowledge_base_dataset():
    """Load actual temporary FAQ JSON from disk, then process all entries into documents."""
    entries, warnings = load_knowledge_base()
    assert len(entries) >= 9

    documents = process_faq_entries(entries)
    assert len(documents) == len(entries)

    for entry, doc in zip(entries, documents):
        assert doc.id == entry.id
        assert doc.metadata["faq_id"] == entry.id
        assert doc.metadata["category"] == entry.category
        assert doc.metadata["source"] == entry.source
        assert doc.metadata["status"] == entry.status
        assert doc.metadata["version"] == entry.version
        assert f"Pertanyaan: {entry.question}" in doc.text
        assert f"Jawaban: {entry.answer}" in doc.text
