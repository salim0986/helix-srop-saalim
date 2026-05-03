"""
POST /v1/chat/{session_id} — send a user message, get assistant reply.
"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import SessionNotFoundError
from app.db.models import Session
from app.db.session import get_db
from app.srop import pipeline

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    content: str


class ChatResponse(BaseModel):
    reply: str
    routed_to: str  # which sub-agent handled this turn
    trace_id: str


@router.post("/chat/{session_id}", response_model=ChatResponse)
async def chat(
    session_id: str,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """
    Run one turn of the SROP pipeline.

    Error cases:
    - Session not found → 404
    - LLM timeout → 504
    """
    result = await pipeline.run(session_id, body.content, db)
    return ChatResponse(reply=result.content, routed_to=result.routed_to, trace_id=result.trace_id)


@router.post("/chat/{session_id}/stream")
async def chat_stream(
    session_id: str,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Stream a chat turn using Server-Sent Events (SSE).

    Validates session existence before StreamingResponse is returned so
    SessionNotFoundError can still map to 404 via the global error handler.
    """
    # Validate before handing off to generator — once StreamingResponse sends
    # headers, exceptions inside the generator cannot produce a 404.
    session_row = await db.get(Session, session_id)
    if session_row is None:
        raise SessionNotFoundError(f"Session {session_id} not found")

    return StreamingResponse(
        pipeline.stream_run(session_id, body.content, db),
        media_type="text/event-stream",
    )
