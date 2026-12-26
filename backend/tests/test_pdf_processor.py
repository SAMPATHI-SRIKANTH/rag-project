"""Unit tests for PDF validation, extraction, and chunking."""

from pathlib import Path

import pytest

from app.services.pdf_processor import (
    PDFProcessingError,
    compute_sha256,
    extract_and_chunk_pdf,
    validate_pdf_bytes,
)
from tests.conftest import make_sample_pdf


def test_validate_pdf_rejects_empty_and_non_pdf() -> None:
    with pytest.raises(PDFProcessingError, match="empty"):
        validate_pdf_bytes(b"", 1024 * 1024)

    with pytest.raises(PDFProcessingError, match="PDF header"):
        validate_pdf_bytes(b"NOT A PDF FILE", 1024 * 1024)

    with pytest.raises(PDFProcessingError, match="maximum allowed size"):
        validate_pdf_bytes(b"%PDF-1.4" + b"0" * 500, 100)


def test_extract_and_chunk_pdf_attaches_metadata(tmp_path: Path) -> None:
    pdf_bytes = make_sample_pdf(
        "DocQuery AI uses FastAPI for ingestion and ChromaDB for vector search."
    )
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)

    file_hash = compute_sha256(pdf_bytes)
    processed = extract_and_chunk_pdf(
        file_path=pdf_path,
        document_id="doc123",
        filename="sample.pdf",
        file_hash=file_hash,
        chunk_size=200,
        chunk_overlap=20,
    )

    assert processed.page_count == 1
    assert len(processed.chunks) >= 1
    chunk = processed.chunks[0]
    assert "FastAPI" in chunk.page_content
    assert chunk.metadata["document_id"] == "doc123"
    assert chunk.metadata["filename"] == "sample.pdf"
    assert chunk.metadata["page"] == 1
    assert chunk.metadata["chunk_index"] == 0
