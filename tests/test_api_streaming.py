"""
Tests for SSE streaming endpoint: POST /v1/chat/{session_id}/stream

Verifies:
1. Stream produces valid SSE lines
2. Stream begins with a `status` event and ends with a `done` event
3. The `done` event contains a trace_id and routed_to field
4. State is persisted after the stream completes
5. Session not found → response body contains error event (or 404 via SessionNotFoundError)
"""
import json

import pytest
import pytest_asyncio
from sqlalchemy import insert

from app.db.models import Session, User
from app.srop.state import SessionState


@pytest_asyncio.fixture
async def streaming_session(db):
    """Create a session ready for streaming tests."""
    await db.execute(insert(User).values(user_id="u_stream", plan_tier="pro"))
    state = SessionState(user_id="u_stream", plan_tier="pro")
    db.add(Session(session_id="sess_stream", user_id="u_stream", state=state.to_db_dict()))
    await db.commit()


@pytest.mark.asyncio
async def test_stream_returns_sse_content_type(client, mock_adk, streaming_session):
    """The streaming endpoint must respond with text/event-stream content type."""
    resp = await client.post(
        "/v1/chat/sess_stream/stream",
        json={"content": "How do I rotate a deploy key?"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]


@pytest.mark.asyncio
async def test_stream_yields_valid_sse_events(client, mock_adk, streaming_session):
    """Stream must yield parseable JSON on every data: line."""
    resp = await client.post(
        "/v1/chat/sess_stream/stream",
        json={"content": "How do I rotate a deploy key?"},
    )
    body = resp.text
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            payload = json.loads(line[len("data: "):])
            events.append(payload)

    assert len(events) >= 2, "Expected at least a status event and a done event"

    event_types = [e["type"] for e in events]
    assert "status" in event_types, "Missing initial status event"
    assert "done" in event_types, "Missing terminal done event"


@pytest.mark.asyncio
async def test_stream_done_event_has_trace_id(client, mock_adk, streaming_session):
    """The final `done` event must include a trace_id and routed_to."""
    resp = await client.post(
        "/v1/chat/sess_stream/stream",
        json={"content": "How do I rotate a deploy key?"},
    )
    body = resp.text
    done_event = None
    for line in body.splitlines():
        if line.startswith("data: "):
            payload = json.loads(line[len("data: "):])
            if payload.get("type") == "done":
                done_event = payload
                break

    assert done_event is not None
    assert "trace_id" in done_event
    assert "routed_to" in done_event
    assert done_event["routed_to"] in ("knowledge", "account", "smalltalk")


@pytest.mark.asyncio
async def test_stream_persists_state_after_completion(client, mock_adk, streaming_session, db):
    """After stream finishes, session turn_count must be incremented in DB."""
    await client.post(
        "/v1/chat/sess_stream/stream",
        json={"content": "How do I rotate a deploy key?"},
    )
    await db.refresh(await db.get(Session, "sess_stream"))
    updated = await db.get(Session, "sess_stream")
    state = SessionState.from_db_dict(updated.state)
    assert state.turn_count == 1


@pytest.mark.asyncio
async def test_stream_session_not_found_returns_404(client, mock_adk):
    """Sending a stream request to a non-existent session must return 404."""
    resp = await client.post(
        "/v1/chat/nonexistent-session/stream",
        json={"content": "hello"},
    )
    assert resp.status_code == 404
