"""Comprehensive test suite for knowledge base subsystem."""

import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from disuruhsuruh_rag.config.settings import Settings
from disuruhsuruh_rag.knowledge_base.models import FAQEntry
from disuruhsuruh_rag.knowledge_base.validators import (
    KnowledgeBaseValidationError,
    validate_faq_collection,
)
from disuruhsuruh_rag.knowledge_base.loader import (
    KnowledgeBaseLoadError,
    load_knowledge_base,
)


# ---------------------------------------------------------------------------
# 1. Valid FAQ entry
# ---------------------------------------------------------------------------
def test_valid_faq_entry():
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "Apa saja layanan yang tersedia?",
        "answer": "Disuruhsuruh menyediakan layanan antar barang, titip beli, dan bersih-bersih.",
        "keywords": ["layanan", "jasa", "antar barang", "titip beli"],
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    entry = FAQEntry(**raw)
    assert entry.id == "FAQ001"
    assert entry.category == "layanan"
    assert entry.question == "Apa saja layanan yang tersedia?"
    assert entry.status == "experimental"
    assert entry.version == 1
    assert len(entry.keywords) == 4


# ---------------------------------------------------------------------------
# 2. Missing required field
# ---------------------------------------------------------------------------
def test_missing_required_field():
    raw = {
        "id": "FAQ001",
        # missing category
        "question": "Apa saja layanan?",
        "answer": "Layanan tersedia.",
        "keywords": ["layanan"],
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "category" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 3. Empty question
# ---------------------------------------------------------------------------
def test_empty_question():
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "   ",  # whitespace only
        "answer": "Layanan tersedia.",
        "keywords": ["layanan"],
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "question" in str(excinfo.value)
    assert "cannot be empty" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 4. Empty answer
# ---------------------------------------------------------------------------
def test_empty_answer():
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "Pertanyaan valid?",
        "answer": "",  # empty
        "keywords": ["layanan"],
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "answer" in str(excinfo.value)
    assert "cannot be empty" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 5. Invalid status
# ---------------------------------------------------------------------------
def test_invalid_status():
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "Pertanyaan valid?",
        "answer": "Jawaban valid.",
        "keywords": ["layanan"],
        "source": "temporary_faq",
        "status": "draft",  # must be 'experimental' or 'official'
        "version": 1,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "status" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 6. Invalid version
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("invalid_version", [0, -1, -5])
def test_invalid_version(invalid_version):
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "Pertanyaan valid?",
        "answer": "Jawaban valid.",
        "keywords": ["layanan"],
        "source": "temporary_faq",
        "status": "experimental",
        "version": invalid_version,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "version" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 7. Invalid keyword entry
# ---------------------------------------------------------------------------
def test_invalid_keyword_entry_empty_string():
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "Pertanyaan valid?",
        "answer": "Jawaban valid.",
        "keywords": ["valid", "   "],
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "keywords" in str(excinfo.value)
    assert "cannot be empty" in str(excinfo.value)


def test_invalid_keyword_entry_non_string():
    raw = {
        "id": "FAQ001",
        "category": "layanan",
        "question": "Pertanyaan valid?",
        "answer": "Jawaban valid.",
        "keywords": ["valid", 123],
        "source": "temporary_faq",
        "status": "experimental",
        "version": 1,
    }
    with pytest.raises(ValidationError) as excinfo:
        FAQEntry(**raw)
    assert "keywords" in str(excinfo.value)
    assert "must be a string" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 8. Duplicate FAQ IDs
# ---------------------------------------------------------------------------
def test_duplicate_faq_ids():
    e1 = FAQEntry(
        id="FAQ001",
        category="cat",
        question="Pertanyaan 1?",
        answer="Jawaban 1.",
        keywords=[],
        source="test",
        status="experimental",
        version=1,
    )
    e2 = FAQEntry(
        id="FAQ001",  # duplicate ID
        category="cat",
        question="Pertanyaan 2 Berbeda?",
        answer="Jawaban 2.",
        keywords=[],
        source="test",
        status="experimental",
        version=1,
    )
    with pytest.raises(KnowledgeBaseValidationError) as excinfo:
        validate_faq_collection([e1, e2])
    assert "Duplicate FAQ ID(s) detected" in str(excinfo.value)
    assert "FAQ001" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 9. Missing JSON file
# ---------------------------------------------------------------------------
def test_missing_json_file(tmp_path: Path):
    non_existent = tmp_path / "does_not_exist.json"
    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_base(path=non_existent)
    assert "not found" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 10. Malformed JSON file
# ---------------------------------------------------------------------------
def test_malformed_json_file(tmp_path: Path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("[{'unclosed': true,]", encoding="utf-8")
    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_base(path=bad_file)
    assert "Invalid JSON syntax" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 11. Incorrect top-level JSON structure
# ---------------------------------------------------------------------------
def test_incorrect_top_level_json_structure(tmp_path: Path):
    dict_file = tmp_path / "not_a_list.json"
    dict_file.write_text('{"faq": []}', encoding="utf-8")
    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_base(path=dict_file)
    assert "Expected a JSON array of FAQ objects" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 12. Valid temporary FAQ dataset loading
# ---------------------------------------------------------------------------
def test_valid_temporary_faq_dataset_loading():
    """Verify that the official temporary dataset in data/knowledge_base/faq.json loads cleanly."""
    entries, warnings = load_knowledge_base()
    assert len(entries) >= 9
    categories = {e.category for e in entries}
    assert "antar_barang" in categories
    assert "titip_beli" in categories
    assert "bersih_bersih" in categories
    for e in entries:
        assert e.source == "temporary_faq"
        assert e.status == "experimental"
        assert e.version >= 1
        assert e.id.startswith("FAQ")


# ---------------------------------------------------------------------------
# Additional: Duplicate question warning and empty collection check
# ---------------------------------------------------------------------------
def test_empty_collection_raises_error():
    with pytest.raises(KnowledgeBaseValidationError) as excinfo:
        validate_faq_collection([])
    assert "empty" in str(excinfo.value)


def test_similar_question_produces_warning():
    e1 = FAQEntry(
        id="FAQ001",
        category="cat",
        question="Bagaimana cara memesan layanan?",
        answer="Jawaban 1.",
        keywords=[],
        source="test",
        status="experimental",
        version=1,
    )
    e2 = FAQEntry(
        id="FAQ002",
        category="cat",
        question="  bagaimana  cara memesan layanan?  ",  # normalized duplicate
        answer="Jawaban 2.",
        keywords=[],
        source="test",
        status="experimental",
        version=1,
    )
    warnings = validate_faq_collection([e1, e2])
    assert len(warnings) == 1
    assert "Potential duplicate question detected" in warnings[0]
