"""Unit tests for KnowledgeDocument schema, JSON loader, and transformation processor."""

import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from disuruhsuruh_rag.document_processing import (
    ProcessedDocument,
    process_knowledge_documents,
    transform_knowledge_document_to_processed,
)
from disuruhsuruh_rag.knowledge_base import (
    KnowledgeBaseLoadError,
    KnowledgeBaseValidationError,
    KnowledgeDocument,
    load_knowledge_documents,
    load_knowledge_documents_from_paths,
)


def _valid_payload(**overrides) -> dict:
    base = {
        "id": "KB001",
        "title": "Profil Bisnis DISURUHSURUH",
        "section": "Profil dan Informasi Umum",
        "category": "umum",
        "content": (
            "DISURUHSURUH adalah layanan bantuan harian berbasis di Samarinda, Kalimantan Timur. "
            "Layanan mencakup pengantaran motor, titip beli, pickup/driver/helper, bersih-bersih, dan cuci tandon."
        ),
        "keywords": ["profil", "samarinda", "layanan"],
        "source": "business_kb_v1",
        "domain": "business",
        "audience": "customer",
        "status": "official",
        "version": 1,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. KnowledgeDocument Validation
# ---------------------------------------------------------------------------
def test_valid_knowledge_document():
    doc = KnowledgeDocument(**_valid_payload())
    assert doc.id == "KB001"
    assert doc.title == "Profil Bisnis DISURUHSURUH"
    assert doc.section == "Profil dan Informasi Umum"
    assert doc.category == "umum"
    assert doc.domain == "business"
    assert doc.audience == "customer"
    assert doc.source == "business_kb_v1"
    assert doc.status == "official"
    assert doc.version == 1
    assert doc.keywords == ["profil", "samarinda", "layanan"]


def test_knowledge_document_trims_strings_and_defaults_keywords():
    payload = _valid_payload(
        id="  KB002  ",
        title="  Layanan Antar Motor  ",
        keywords=["  kurir ", " antar motor  "],
    )
    del payload["keywords"]
    doc = KnowledgeDocument(**payload)
    assert doc.id == "KB002"
    assert doc.title == "Layanan Antar Motor"
    assert doc.keywords == []


@pytest.mark.parametrize(
    "missing_field",
    [
        "id",
        "title",
        "section",
        "category",
        "content",
        "source",
        "domain",
        "audience",
        "status",
        "version",
    ],
)
def test_missing_required_field_rejected(missing_field):
    payload = _valid_payload()
    del payload[missing_field]
    with pytest.raises(ValidationError) as excinfo:
        KnowledgeDocument(**payload)
    assert missing_field in str(excinfo.value)


@pytest.mark.parametrize(
    "string_field",
    ["id", "title", "section", "category", "content", "source", "domain", "audience"],
)
@pytest.mark.parametrize("bad_value", ["", "   ", "\t\n"])
def test_empty_or_whitespace_string_rejected(string_field, bad_value):
    payload = _valid_payload(**{string_field: bad_value})
    with pytest.raises(ValidationError) as excinfo:
        KnowledgeDocument(**payload)
    assert string_field in str(excinfo.value)
    assert "cannot be empty" in str(excinfo.value)


@pytest.mark.parametrize("bad_status", ["draft", "archived", "internal", ""])
def test_invalid_status_rejected(bad_status):
    with pytest.raises(ValidationError) as excinfo:
        KnowledgeDocument(**_valid_payload(status=bad_status))
    assert "status" in str(excinfo.value)


@pytest.mark.parametrize("bad_version", [0, -1, -10])
def test_invalid_version_rejected(bad_version):
    with pytest.raises(ValidationError) as excinfo:
        KnowledgeDocument(**_valid_payload(version=bad_version))
    assert "version" in str(excinfo.value)


@pytest.mark.parametrize(
    "bad_keywords",
    [
        "not_a_list",
        ["valid", "   "],
        ["valid", ""],
        ["valid", 123],
    ],
)
def test_invalid_keywords_rejected(bad_keywords):
    with pytest.raises(ValidationError):
        KnowledgeDocument(**_valid_payload(keywords=bad_keywords))


# ---------------------------------------------------------------------------
# 2. Document Transformation
# ---------------------------------------------------------------------------
def test_transform_knowledge_document_exact_format_and_id():
    doc = KnowledgeDocument(**_valid_payload())
    processed = transform_knowledge_document_to_processed(doc)

    assert isinstance(processed, ProcessedDocument)
    assert processed.id == "KB001"
    expected_text = (
        f"Judul: {doc.title}\n"
        f"Bagian: {doc.section}\n"
        f"Kategori: {doc.category}\n"
        "Kata kunci: profil, samarinda, layanan\n\n"
        f"{doc.content}"
    )
    assert processed.text == expected_text


def test_transform_keyword_ordering_preserved():
    doc = KnowledgeDocument(**_valid_payload(keywords=["tarif motor", "ongkir", "biaya pengiriman"]))
    processed = transform_knowledge_document_to_processed(doc)

    assert "Kata kunci: tarif motor, ongkir, biaya pengiriman\n\n" in processed.text


def test_transform_without_keywords_omits_keyword_line():
    doc = KnowledgeDocument(**_valid_payload(keywords=[]))
    processed = transform_knowledge_document_to_processed(doc)

    expected_text = (
        f"Judul: {doc.title}\n"
        f"Bagian: {doc.section}\n"
        f"Kategori: {doc.category}\n\n"
        f"{doc.content}"
    )
    assert processed.text == expected_text
    assert "Kata kunci:" not in processed.text


def test_transform_preserves_primitive_metadata_and_excludes_keywords_from_metadata():
    doc = KnowledgeDocument(**_valid_payload(keywords=["kata_kunci_1", "kata_kunci_2"]))
    processed = transform_knowledge_document_to_processed(doc)

    assert processed.metadata == {
        "document_id": "KB001",
        "title": doc.title,
        "section": doc.section,
        "category": "umum",
        "domain": "business",
        "audience": "customer",
        "source": "business_kb_v1",
        "status": "official",
        "version": 1,
    }
    for value in processed.metadata.values():
        assert isinstance(value, (str, int, float, bool))
    assert "keywords" not in processed.metadata
    assert "Kata kunci: kata_kunci_1, kata_kunci_2" in processed.text


def test_transform_no_artificial_faq_formatting_and_no_truncation():
    long_content = "\n\n".join(
        [f"Paragraf {i}: Ketentuan operasional dan estimasi biaya layanan nomor {i}." for i in range(1, 35)]
    )
    doc = KnowledgeDocument(
        **_valid_payload(
            id="KB007",
            title="Estimasi Tarif dan Ketentuan",
            section="Harga dan Estimasi",
            category="tarif",
            content=long_content,
        )
    )
    processed = transform_knowledge_document_to_processed(doc)

    assert "Pertanyaan:" not in processed.text
    assert "Jawaban:" not in processed.text
    assert processed.text.endswith(long_content)
    assert len(long_content) > 2000


# ---------------------------------------------------------------------------
# 3. Collection Processing
# ---------------------------------------------------------------------------
def test_process_knowledge_documents_multiple_and_ordering():
    docs = [
        KnowledgeDocument(**_valid_payload(id="KB003", title="Titip Beli")),
        KnowledgeDocument(**_valid_payload(id="KB001", title="Profil")),
        KnowledgeDocument(**_valid_payload(id="KB002", title="Antar Motor")),
    ]
    processed = process_knowledge_documents(docs)

    assert isinstance(processed, list)
    assert len(processed) == 3
    assert all(isinstance(item, ProcessedDocument) for item in processed)
    assert [item.id for item in processed] == ["KB003", "KB001", "KB002"]


def test_process_knowledge_documents_empty_returns_empty_list():
    assert process_knowledge_documents([]) == []


def test_process_knowledge_documents_rejects_duplicate_ids():
    docs = [
        KnowledgeDocument(**_valid_payload(id="KB001", title="Dokumen A")),
        KnowledgeDocument(**_valid_payload(id="KB002", title="Dokumen B")),
        KnowledgeDocument(**_valid_payload(id="KB001", title="Dokumen Duplikat")),
    ]
    with pytest.raises(KnowledgeBaseValidationError) as excinfo:
        process_knowledge_documents(docs)
    assert "KB001" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 4. KnowledgeDocument JSON Loader
# ---------------------------------------------------------------------------
def test_load_knowledge_documents_multiple_and_preserves_order(tmp_path: Path):
    kb_file = tmp_path / "business_kb.json"
    items = [
        _valid_payload(id="KB003", title="Titip Beli"),
        _valid_payload(id="KB001", title="Profil"),
        _valid_payload(id="KB002", title="Antar Motor"),
    ]
    kb_file.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    loaded = load_knowledge_documents(kb_file)
    assert isinstance(loaded, list)
    assert len(loaded) == 3
    assert all(isinstance(item, KnowledgeDocument) for item in loaded)
    assert [item.id for item in loaded] == ["KB003", "KB001", "KB002"]


def test_load_knowledge_documents_empty_array_returns_empty_list(tmp_path: Path):
    kb_file = tmp_path / "empty.json"
    kb_file.write_text("[]", encoding="utf-8")

    loaded = load_knowledge_documents(kb_file)
    assert loaded == []


def test_load_knowledge_documents_missing_file_raises_load_error(tmp_path: Path):
    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_documents(tmp_path / "missing.json")
    assert "not found" in str(excinfo.value)


def test_load_knowledge_documents_invalid_json_raises_load_error(tmp_path: Path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("[{'broken': true,]", encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_documents(bad_file)
    assert "Invalid JSON syntax" in str(excinfo.value)


def test_load_knowledge_documents_non_array_root_raises_load_error(tmp_path: Path):
    obj_file = tmp_path / "object.json"
    obj_file.write_text('{"documents": []}', encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_documents(obj_file)
    assert "Expected a JSON array of knowledge document objects" in str(excinfo.value)


def test_load_knowledge_documents_non_dict_entry_raises_load_error(tmp_path: Path):
    bad_entry_file = tmp_path / "bad_entry.json"
    bad_entry_file.write_text('["not_an_object"]', encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_documents(bad_entry_file)
    assert "expected JSON object (dict)" in str(excinfo.value)


def test_load_knowledge_documents_missing_required_field_raises_load_error(tmp_path: Path):
    payload = _valid_payload()
    del payload["domain"]
    kb_file = tmp_path / "missing_field.json"
    kb_file.write_text(json.dumps([payload]), encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_documents(kb_file)
    assert "domain" in str(excinfo.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "draft"},
        {"version": 0},
        {"version": "not_an_int"},
        {"keywords": "not_a_list"},
    ],
)
def test_load_knowledge_documents_invalid_field_values_raise_load_error(tmp_path: Path, overrides):
    kb_file = tmp_path / "invalid_values.json"
    kb_file.write_text(json.dumps([_valid_payload(**overrides)]), encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError):
        load_knowledge_documents(kb_file)


def test_load_knowledge_documents_duplicate_ids_raise_validation_error(tmp_path: Path):
    kb_file = tmp_path / "duplicates.json"
    items = [
        _valid_payload(id="KB001", title="Dokumen A"),
        _valid_payload(id="KB002", title="Dokumen B"),
        _valid_payload(id="KB001", title="Dokumen Duplikat"),
    ]
    kb_file.write_text(json.dumps(items), encoding="utf-8")

    with pytest.raises(KnowledgeBaseValidationError) as excinfo:
        load_knowledge_documents(kb_file)
    assert "KB001" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 5. Multi-Source KnowledgeDocument Loader
# ---------------------------------------------------------------------------
def test_load_knowledge_documents_from_paths_preserves_order_and_metadata(tmp_path: Path):
    file1 = tmp_path / "business.json"
    file2 = tmp_path / "website.json"
    file1.write_text(
        json.dumps(
            [
                _valid_payload(id="BIZ-002", domain="business_services", source="Business KB v1.0"),
                _valid_payload(id="BIZ-001", domain="business_services", source="Business KB v1.0"),
            ]
        ),
        encoding="utf-8",
    )
    file2.write_text(
        json.dumps(
            [
                _valid_payload(id="WEB-001", domain="website_usage", source="Website KB v1.0"),
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_knowledge_documents_from_paths([file1, file2])
    assert [d.id for d in loaded] == ["BIZ-002", "BIZ-001", "WEB-001"]
    assert [d.domain for d in loaded] == ["business_services", "business_services", "website_usage"]
    assert [d.source for d in loaded] == ["Business KB v1.0", "Business KB v1.0", "Website KB v1.0"]


def test_load_knowledge_documents_from_paths_detects_cross_file_duplicate_ids(tmp_path: Path):
    file1 = tmp_path / "part1.json"
    file2 = tmp_path / "part2.json"
    file1.write_text(json.dumps([_valid_payload(id="DOC-001")]), encoding="utf-8")
    file2.write_text(json.dumps([_valid_payload(id="DOC-001", title="Duplicate Across File")]), encoding="utf-8")

    with pytest.raises(KnowledgeBaseValidationError) as excinfo:
        load_knowledge_documents_from_paths([file1, file2])
    assert "DOC-001" in str(excinfo.value)


def test_load_knowledge_documents_from_paths_empty_and_invalid_inputs(tmp_path: Path):
    assert load_knowledge_documents_from_paths([]) == []

    with pytest.raises(KnowledgeBaseLoadError):
        load_knowledge_documents_from_paths("single_string_path.json")  # type: ignore[arg-type]

    valid_file = tmp_path / "valid.json"
    bad_file = tmp_path / "bad.json"
    valid_file.write_text(json.dumps([_valid_payload(id="BIZ-001")]), encoding="utf-8")
    bad_file.write_text("{broken json", encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError) as excinfo:
        load_knowledge_documents_from_paths([valid_file, bad_file])
    assert "Invalid JSON syntax" in str(excinfo.value)

    bad_schema_file = tmp_path / "bad_schema.json"
    payload = _valid_payload(id="WEB-001")
    del payload["domain"]
    bad_schema_file.write_text(json.dumps([payload]), encoding="utf-8")

    with pytest.raises(KnowledgeBaseLoadError) as excinfo_schema:
        load_knowledge_documents_from_paths([valid_file, bad_schema_file])
    assert "domain" in str(excinfo_schema.value)


def test_load_official_business_and_website_kbs_combined():
    project_root = Path(__file__).resolve().parents[1]
    biz_path = project_root / "data" / "knowledge_base" / "business_kb.json"
    web_path = project_root / "data" / "knowledge_base" / "website_kb.json"

    combined = load_knowledge_documents_from_paths([biz_path, web_path])
    assert len(combined) == 29
    assert len({d.id for d in combined}) == 29
    assert {d.domain for d in combined} == {"business_services", "website_usage"}
    assert {d.source for d in combined} == {"Business Knowledge Base v1.0", "Website Knowledge Base v1.0"}
