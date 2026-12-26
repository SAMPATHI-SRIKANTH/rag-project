"""Persistent ChromaDB vector store wrapper with cosine similarity and filtering."""

import logging
from pathlib import Path
from typing import Any

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages document chunk embeddings and filtered similarity retrieval."""

    COLLECTION_NAME = "docquery_documents"

    def __init__(self, persist_directory: str | Path, embeddings: Embeddings) -> None:
        self._persist_directory = str(persist_directory)
        self._embeddings = embeddings
        self._store = Chroma(
            collection_name=self.COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=self._persist_directory,
            collection_metadata={"hnsw:space": "cosine"},
            client_settings=ChromaSettings(anonymized_telemetry=False),
        )

    def add_chunks(self, chunks: list[Document]) -> list[str]:
        """Embed and persist document chunks with deterministic IDs."""
        if not chunks:
            return []
        ids = [
            f"{chunk.metadata['document_id']}_{chunk.metadata['chunk_index']}"
            for chunk in chunks
        ]
        self._store.add_documents(documents=chunks, ids=ids)
        logger.info("Indexed %d chunks into ChromaDB", len(chunks))
        return ids

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top-k chunks with normalized relevance scores in [0, 1]."""
        total = self.count_vectors()
        if total == 0:
            return []

        search_k = min(k, total)
        where_filter: dict[str, Any] | None = None
        if document_ids:
            if len(document_ids) == 1:
                where_filter = {"document_id": document_ids[0]}
            else:
                where_filter = {"document_id": {"$in": document_ids}}

        results = self._store.similarity_search_with_relevance_scores(
            query=query,
            k=search_k,
            filter=where_filter,
        )
        # Clamp scores into [0.0, 1.0] for numerical stability
        return [(doc, max(0.0, min(1.0, float(score)))) for doc, score in results]

    def delete_document(self, document_id: str) -> None:
        """Remove all vector chunks belonging to a document_id."""
        collection = self._store._collection
        collection.delete(where={"document_id": document_id})
        logger.info("Deleted vectors for document_id=%s", document_id)

    def count_vectors(self) -> int:
        """Return total number of stored chunk embeddings."""
        try:
            return self._store._collection.count()
        except Exception:
            return 0
