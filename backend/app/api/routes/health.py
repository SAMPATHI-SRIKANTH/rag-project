"""Health check and system status endpoint."""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_document_registry, get_optional_vector_store
from app.core.config import Settings, get_settings
from app.schemas.models import HealthResponse
from app.services.document_registry import DocumentRegistry
from app.services.vector_store import VectorStoreManager

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_settings),
    registry: DocumentRegistry = Depends(get_document_registry),
    vector_store: VectorStoreManager | None = Depends(get_optional_vector_store),
) -> HealthResponse:
    chat_model = (
        settings.gemini_chat_model
        if settings.llm_provider == "gemini"
        else settings.openai_chat_model
    )
    embedding_model = (
        settings.gemini_embedding_model
        if settings.llm_provider == "gemini"
        else settings.openai_embedding_model
    )

    total_vectors = vector_store.count_vectors() if vector_store is not None else 0

    return HealthResponse(
        status="ok",
        version=settings.app_version,
        active_provider=settings.llm_provider,
        chat_model=chat_model,
        embedding_model=embedding_model,
        indexed_documents=len(registry.list_documents()),
        total_vectors=total_vectors,
    )
