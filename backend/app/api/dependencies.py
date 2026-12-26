"""FastAPI dependency providers for shared application services."""

from fastapi import Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.services.document_registry import DocumentRegistry
from app.services.llm_factory import LLMFactory, ProviderConfigurationError
from app.services.rag_engine import RAGEngine
from app.services.vector_store import VectorStoreManager

_registry_instance: DocumentRegistry | None = None
_vector_store_instance: VectorStoreManager | None = None


def get_document_registry(
    settings: Settings = Depends(get_settings),
) -> DocumentRegistry:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = DocumentRegistry(settings.metadata_db_path)
    return _registry_instance


def get_vector_store(
    settings: Settings = Depends(get_settings),
) -> VectorStoreManager:
    global _vector_store_instance
    if _vector_store_instance is None:
        try:
            embeddings, _, _ = LLMFactory.create_embeddings(settings)
        except ProviderConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        _vector_store_instance = VectorStoreManager(
            persist_directory=settings.chroma_persist_dir,
            embeddings=embeddings,
        )
    return _vector_store_instance


def get_optional_vector_store(
    settings: Settings = Depends(get_settings),
) -> VectorStoreManager | None:
    """Return VectorStoreManager if provider credentials are configured, else None."""
    try:
        return get_vector_store(settings)
    except HTTPException:
        return None


def get_rag_engine(
    settings: Settings = Depends(get_settings),
    vector_store: VectorStoreManager = Depends(get_vector_store),
) -> RAGEngine:
    return RAGEngine(settings=settings, vector_store=vector_store)
