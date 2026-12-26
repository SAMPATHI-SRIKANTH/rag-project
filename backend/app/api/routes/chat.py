"""Chat query endpoints (JSON and real-time Server-Sent Events streaming)."""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_rag_engine
from app.schemas.models import ChatRequest, ChatResponse
from app.services.llm_factory import ProviderConfigurationError
from app.services.rag_engine import RAGEngine

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
async def chat_with_documents(
    payload: ChatRequest,
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> ChatResponse:
    """Answer a question grounded strictly in the uploaded PDFs."""
    try:
        return await rag_engine.answer(
            question=payload.question,
            document_ids=payload.document_ids,
            chat_history=payload.chat_history,
            provider_override=payload.provider,
        )
    except ProviderConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/stream")
async def stream_chat_with_documents(
    payload: ChatRequest,
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> StreamingResponse:
    """Stream grounded answer tokens and source citations over SSE."""
    try:
        generator = rag_engine.stream_answer(
            question=payload.question,
            document_ids=payload.document_ids,
            chat_history=payload.chat_history,
            provider_override=payload.provider,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except ProviderConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
