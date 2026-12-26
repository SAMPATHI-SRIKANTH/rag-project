"""Pydantic request and response schemas for the API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata persisted for each ingested PDF document."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    uploaded_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading and indexing a PDF."""

    document: DocumentMetadata
    duplicate: bool = False
    message: str


class DocumentListResponse(BaseModel):
    """List of all indexed documents."""

    documents: list[DocumentMetadata]
    total_chunks: int


class ChatTurn(BaseModel):
    """Single conversational turn for multi-turn RAG context."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Payload for querying indexed documents."""

    question: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval scope.",
    )
    chat_history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=20,
        description="Recent conversation turns for follow-up question contextualization.",
    )
    provider: Literal["gemini", "openai"] | None = Field(
        default=None,
        description="Optional per-request LLM provider override.",
    )


class SourceCitation(BaseModel):
    """A single grounded source chunk cited in an answer."""

    document_id: str
    filename: str
    page: int
    relevance_score: float
    excerpt: str


class ChatResponse(BaseModel):
    """Structured RAG response containing answer and grounded citations."""

    answer: str
    sources: list[SourceCitation]
    provider: str
    model: str
    grounded: bool


class HealthResponse(BaseModel):
    """System health and active configuration summary."""

    status: str
    version: str
    active_provider: str
    chat_model: str
    embedding_model: str
    indexed_documents: int
    total_vectors: int
