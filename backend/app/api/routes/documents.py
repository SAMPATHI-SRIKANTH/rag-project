"""Document upload, listing, and deletion endpoints."""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.api.dependencies import get_document_registry, get_vector_store
from app.core.config import Settings, get_settings
from app.schemas.models import (
    DocumentListResponse,
    DocumentMetadata,
    DocumentUploadResponse,
)
from app.services.document_registry import DocumentRegistry
from app.services.pdf_processor import (
    PDFProcessingError,
    compute_sha256,
    extract_and_chunk_pdf,
    validate_pdf_bytes,
)
from app.services.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    registry: DocumentRegistry = Depends(get_document_registry),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> DocumentUploadResponse:
    """Validate, deduplicate, extract, chunk, and vector-index an uploaded PDF."""
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are supported.",
        )

    raw_bytes = await file.read()
    try:
        validate_pdf_bytes(raw_bytes, settings.max_file_size_bytes)
    except PDFProcessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    file_hash = compute_sha256(raw_bytes)
    existing = registry.get_by_hash(file_hash)
    if existing is not None:
        return DocumentUploadResponse(
            document=existing,
            duplicate=True,
            message=f"'{filename}' matches already-indexed '{existing.filename}'. Reusing existing index.",
        )

    document_id = uuid.uuid4().hex[:12]
    saved_path = Path(settings.upload_dir) / f"{document_id}_{filename}"
    saved_path.write_bytes(raw_bytes)

    try:
        processed = extract_and_chunk_pdf(
            file_path=saved_path,
            document_id=document_id,
            filename=filename,
            file_hash=file_hash,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        vector_store.add_chunks(processed.chunks)
    except PDFProcessingError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        logger.exception("Failed indexing PDF %s", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document: {exc}",
        ) from exc

    metadata = DocumentMetadata(
        document_id=document_id,
        filename=filename,
        file_hash=file_hash,
        file_size_bytes=len(raw_bytes),
        page_count=processed.page_count,
        chunk_count=len(processed.chunks),
        uploaded_at=datetime.now(timezone.utc),
    )
    registry.add(metadata)

    return DocumentUploadResponse(
        document=metadata,
        duplicate=False,
        message=f"Indexed {metadata.page_count} pages into {metadata.chunk_count} searchable chunks.",
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    registry: DocumentRegistry = Depends(get_document_registry),
) -> DocumentListResponse:
    """Return all indexed PDF documents sorted newest-first."""
    docs = registry.list_documents()
    total_chunks = sum(d.chunk_count for d in docs)
    return DocumentListResponse(documents=docs, total_chunks=total_chunks)


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: str,
    settings: Settings = Depends(get_settings),
    registry: DocumentRegistry = Depends(get_document_registry),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> dict[str, str]:
    """Delete a document from metadata registry, vector store, and local storage."""
    removed = registry.delete(document_id)
    if removed is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )

    vector_store.delete_document(document_id)
    saved_path = Path(settings.upload_dir) / f"{document_id}_{removed.filename}"
    saved_path.unlink(missing_ok=True)

    return {"status": "deleted", "document_id": document_id, "filename": removed.filename}
