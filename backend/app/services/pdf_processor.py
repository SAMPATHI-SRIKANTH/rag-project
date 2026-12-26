"""PDF validation, page-level text extraction, and semantic chunking."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class PDFProcessingError(ValueError):
    """Raised when an uploaded file is invalid, corrupted, or contains no text."""


@dataclass(frozen=True)
class ProcessedPDF:
    """Result of extracting and chunking a PDF file."""

    file_hash: str
    page_count: int
    chunks: list[Document]


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 digest for content-based deduplication."""
    return hashlib.sha256(data).hexdigest()


def _clean_text(text: str) -> str:
    """Normalize excessive whitespace while preserving paragraph boundaries."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_pdf_bytes(data: bytes, max_size_bytes: int) -> None:
    """Validate file size and PDF magic header bytes."""
    if not data:
        raise PDFProcessingError("Uploaded file is empty.")
    if len(data) > max_size_bytes:
        limit_mb = max_size_bytes // (1024 * 1024)
        raise PDFProcessingError(f"File exceeds maximum allowed size of {limit_mb} MB.")
    if not data.lstrip().startswith(b"%PDF-"):
        raise PDFProcessingError("Invalid file format: expected a valid PDF header (%PDF-).")


def extract_and_chunk_pdf(
    file_path: Path,
    document_id: str,
    filename: str,
    file_hash: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> ProcessedPDF:
    """Extract text page-by-page from a PDF and split into overlapping chunks."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise PDFProcessingError(f"Could not parse PDF '{filename}': {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise PDFProcessingError(
                f"PDF '{filename}' is password-protected and cannot be read."
            ) from exc

    page_count = len(reader.pages)
    if page_count == 0:
        raise PDFProcessingError(f"PDF '{filename}' contains zero pages.")

    page_docs: list[Document] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if not cleaned:
            continue
        page_docs.append(
            Document(
                page_content=cleaned,
                metadata={
                    "document_id": document_id,
                    "filename": filename,
                    "page": idx,
                    "file_hash": file_hash,
                },
            )
        )

    if not page_docs:
        raise PDFProcessingError(
            f"No extractable text found in '{filename}'. "
            "If this is a scanned image PDF, OCR preprocessing is required."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(page_docs)
    for chunk_idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = chunk_idx

    return ProcessedPDF(
        file_hash=file_hash,
        page_count=page_count,
        chunks=chunks,
    )
