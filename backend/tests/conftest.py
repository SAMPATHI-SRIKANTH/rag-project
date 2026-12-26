"""Pytest fixtures with deterministic fake embeddings and chat models."""

import math
import re
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.api.dependencies import (
    get_document_registry,
    get_optional_vector_store,
    get_rag_engine,
    get_vector_store,
)
from app.core.config import Settings, get_settings
from app.main import create_app
from app.services.document_registry import DocumentRegistry
from app.services.llm_factory import LLMFactory
from app.services.rag_engine import RAGEngine
from app.services.vector_store import VectorStoreManager


def make_sample_pdf(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"endstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(pdf)


class DeterministicEmbeddings(Embeddings):
    """Lightweight keyword-hashed embeddings for offline cosine similarity tests."""

    DIM = 64

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            idx = sum(ord(c) for c in tok) % self.DIM
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeGroundedChatModel(BaseChatModel):
    """Deterministic fake chat model returning grounded answers based on retrieved context."""

    model_name: str = "fake-chat-v1"

    @property
    def _llm_type(self) -> str:
        return "fake-grounded-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_content = str(messages[-1].content)
        if "<retrieved_context>" in last_content:
            reply = "Based on the uploaded document, FastAPI and ChromaDB power the RAG pipeline [architecture.pdf, Page 1]."
        else:
            reply = last_content
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, **kwargs)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        text = self._generate(messages).generations[0].message.content
        for word in str(text).split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._stream(messages, stop=stop, **kwargs):
            yield chunk


@pytest.fixture()
def test_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide an isolated FastAPI TestClient backed by temp storage and fake models."""
    settings = Settings(
        llm_provider="gemini",
        google_api_key="test-key",
        chroma_persist_dir=str(tmp_path / "chroma"),
        upload_dir=str(tmp_path / "uploads"),
        metadata_db_path=str(tmp_path / "documents.json"),
        relevance_score_threshold=0.20,
    )
    settings.ensure_directories()

    registry = DocumentRegistry(settings.metadata_db_path)
    embeddings = DeterministicEmbeddings()
    vector_store = VectorStoreManager(settings.chroma_persist_dir, embeddings)
    rag_engine = RAGEngine(settings=settings, vector_store=vector_store)

    monkeypatch.setattr(
        LLMFactory,
        "create_chat_model",
        classmethod(lambda cls, s, provider_override=None, streaming=False: (FakeGroundedChatModel(), "gemini", "fake-gemini")),
    )
    monkeypatch.setattr(
        LLMFactory,
        "create_embeddings",
        classmethod(lambda cls, s, provider_override=None: (embeddings, "gemini", "fake-embed")),
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_document_registry] = lambda: registry
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_optional_vector_store] = lambda: vector_store
    app.dependency_overrides[get_rag_engine] = lambda: rag_engine

    with TestClient(app) as client:
        yield client
