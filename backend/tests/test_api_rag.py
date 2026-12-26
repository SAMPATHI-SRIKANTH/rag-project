"""Integration tests for FastAPI upload, RAG Q&A, streaming, and deletion."""

from fastapi.testclient import TestClient

from tests.conftest import make_sample_pdf


def test_health_endpoint(test_client: TestClient) -> None:
    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["active_provider"] == "gemini"
    assert data["indexed_documents"] == 0


def test_upload_deduplication_and_delete_lifecycle(test_client: TestClient) -> None:
    pdf_bytes = make_sample_pdf("FastAPI and ChromaDB power the RAG retrieval pipeline.")

    # Reject non-PDF extension
    bad = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400

    # Upload valid PDF
    resp1 = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("architecture.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp1.status_code == 201
    body1 = resp1.json()
    assert body1["duplicate"] is False
    doc_id = body1["document"]["document_id"]
    assert body1["document"]["page_count"] == 1
    assert body1["document"]["chunk_count"] >= 1

    # Duplicate upload should reuse existing document
    resp2 = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp2.status_code == 201
    assert resp2.json()["duplicate"] is True
    assert resp2.json()["document"]["document_id"] == doc_id

    # Listing returns 1 document
    listed = test_client.get("/api/v1/documents").json()
    assert len(listed["documents"]) == 1

    # Delete document
    deleted = test_client.delete(f"/api/v1/documents/{doc_id}")
    assert deleted.status_code == 200
    assert test_client.get("/api/v1/documents").json()["documents"] == []


def test_rag_grounded_answer_and_threshold_refusal(test_client: TestClient) -> None:
    pdf_bytes = make_sample_pdf(
        "FastAPI handles PDF uploads and ChromaDB stores vector embeddings for RAG."
    )
    upload = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("architecture.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201

    # Relevant query -> grounded response with source citations
    chat = test_client.post(
        "/api/v1/chat",
        json={"question": "How does FastAPI and ChromaDB work in RAG?"},
    )
    assert chat.status_code == 200
    data = chat.json()
    assert data["grounded"] is True
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["filename"] == "architecture.pdf"
    assert data["sources"][0]["page"] == 1

    # Completely unrelated query -> fails relevance threshold -> refuses without hallucinating
    unrelated = test_client.post(
        "/api/v1/chat",
        json={"question": "zzzzqxwvy quantumbanana"},
    )
    assert unrelated.status_code == 200
    refusal = unrelated.json()
    assert refusal["grounded"] is False
    assert refusal["sources"] == []
    assert "could not find" in refusal["answer"].lower()


def test_rag_sse_streaming_endpoint(test_client: TestClient) -> None:
    pdf_bytes = make_sample_pdf("FastAPI handles PDF uploads and ChromaDB stores vector embeddings.")
    test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("architecture.pdf", pdf_bytes, "application/pdf")},
    )

    with test_client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"question": "What does FastAPI handle with ChromaDB?"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "event: metadata" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "architecture.pdf" in body
