"""
End-to-end tests — require a real GOOGLE_API_KEY and live LLM.

Run with:
    uv run pytest tests/test_e2e.py -m e2e -v -s

These tests are EXCLUDED from the standard `pytest tests/` run.
They validate:
  1. RAG ingestion pipeline (real embeddings → ChromaDB)
  2. Full chat turn: routing, tool calls, state, trace
  3. Multi-turn state persistence across real turns
  4. Streaming SSE endpoint delivers events in order
  5. Concurrent sessions don't bleed state into each other
  6. Error recovery: bad session → 404, not 500

PRE-CONDITIONS:
  - GOOGLE_API_KEY must be set in .env
  - `uv run python -m app.rag.ingest --path docs/` must have been run first
"""

import asyncio
import json
import os

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

# Skip entire module if no real key
pytestmark = pytest.mark.e2e

REAL_KEY = os.environ.get("GOOGLE_API_KEY", "")
if not REAL_KEY or REAL_KEY == "dummy_for_tests":
    pytestmark = pytest.mark.skip(reason="GOOGLE_API_KEY not set — skipping e2e tests")


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest_asyncio.fixture(scope="module")
async def real_engine():
    """Reuses the actual dev SQLite DB (helix_srop.db) so state persists across tests."""
    from app.db.models import Base
    from app.settings import settings

    engine = create_async_engine(settings.database_url, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture(scope="module")
async def e2e_client(real_engine):
    """
    Real ASGI client with NO dependency overrides.
    All DB calls, embeddings, and LLM calls are live.
    """
    from app.main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


# ── 1. Healthz sanity ─────────────────────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_healthz(e2e_client):
    """Server must be up and healthy before any pipeline tests run."""
    resp = await e2e_client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ── 2. Session creation ────────────────────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_create_session(e2e_client):
    """Sessions endpoint must create a row in the real DB."""
    resp = await e2e_client.post(
        "/v1/sessions",
        json={"user_id": "e2e_user_001", "plan_tier": "pro"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "session_id" in data
    assert data["user_id"] == "e2e_user_001"


# ── 3. Full knowledge query pipeline ─────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_knowledge_query_full_pipeline(e2e_client):
    """
    Real end-to-end: knowledge question → ADK routes to knowledge_agent →
    search_docs hits ChromaDB → LLM answers with chunk citations.

    Validates:
    - routed_to == "knowledge"
    - reply is non-empty
    - trace_id returned
    - trace has retrieved_chunk_ids (RAG actually fired)
    """
    # Create session
    sess = await e2e_client.post(
        "/v1/sessions",
        json={"user_id": "e2e_user_002", "plan_tier": "pro"},
    )
    session_id = sess.json()["session_id"]

    # Send knowledge question
    resp = await e2e_client.post(
        f"/v1/chat/{session_id}",
        json={"content": "How do I rotate a deploy key on Helix?"},
    )
    assert resp.status_code == 200, f"Unexpected status: {resp.status_code} — {resp.text}"
    body = resp.json()

    assert body["routed_to"] == "knowledge", (
        f"Expected routed_to='knowledge', got '{body['routed_to']}'\n"
        f"Reply was: {body['reply']}"
    )
    assert len(body["reply"]) > 20, "Reply is suspiciously short"
    assert body["trace_id"], "trace_id must be set"

    # Verify trace has chunk IDs (RAG actually ran)
    trace_resp = await e2e_client.get(f"/v1/traces/{body['trace_id']}")
    assert trace_resp.status_code == 200
    trace = trace_resp.json()
    assert len(trace["retrieved_chunk_ids"]) > 0, (
        "RAG search_docs must return at least one chunk for a knowledge query"
    )
    assert trace["latency_ms"] > 0


# ── 4. Multi-turn state persistence ──────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_multi_turn_state_persistence(e2e_client):
    """
    Turn 1: knowledge question (agent learns user is on 'enterprise' plan from context)
    Turn 2: asks about their plan tier — agent must answer 'enterprise' from injected state.

    This is the core 'state persists across turns' rubric requirement with a real LLM.
    """
    sess = await e2e_client.post(
        "/v1/sessions",
        json={"user_id": "e2e_user_003", "plan_tier": "enterprise"},
    )
    session_id = sess.json()["session_id"]

    # Turn 1 — grounding turn
    r1 = await e2e_client.post(
        f"/v1/chat/{session_id}",
        json={"content": "What are the storage limits on Helix?"},
    )
    assert r1.status_code == 200

    # Turn 2 — state-dependent follow-up
    r2 = await e2e_client.post(
        f"/v1/chat/{session_id}",
        json={"content": "What plan am I on?"},
    )
    assert r2.status_code == 200
    reply = r2.json()["reply"].lower()
    assert "enterprise" in reply, (
        f"Agent must know plan_tier from injected state. Reply was: {r2.json()['reply']}"
    )


# ── 5. Account agent routing ──────────────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_account_query_routes_to_account_agent(e2e_client):
    """
    Account question (recent builds, usage) must route to account_agent,
    not knowledge_agent.
    """
    sess = await e2e_client.post(
        "/v1/sessions",
        json={"user_id": "e2e_user_004", "plan_tier": "free"},
    )
    session_id = sess.json()["session_id"]

    resp = await e2e_client.post(
        f"/v1/chat/{session_id}",
        json={"content": "Show me my recent CI builds"},
    )
    assert resp.status_code == 200
    assert resp.json()["routed_to"] == "account", (
        f"Expected 'account', got '{resp.json()['routed_to']}'"
    )


# ── 6. Streaming SSE — real tokens ────────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_streaming_delivers_events_in_order(e2e_client):
    """
    SSE stream must deliver: status → (tool_call?) → message → done
    in that order, and the final `done` must have a valid trace_id.
    """
    sess = await e2e_client.post(
        "/v1/sessions",
        json={"user_id": "e2e_user_005", "plan_tier": "pro"},
    )
    session_id = sess.json()["session_id"]

    resp = await e2e_client.post(
        f"/v1/chat/{session_id}/stream",
        json={"content": "How do I configure a webhook on Helix?"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))

    event_types = [e["type"] for e in events]
    assert event_types[0] == "status", f"First event must be 'status', got: {event_types}"
    assert event_types[-1] == "done", f"Last event must be 'done', got: {event_types}"

    done = events[-1]
    assert "trace_id" in done
    assert "routed_to" in done
    assert done["routed_to"] in ("knowledge", "account", "smalltalk")


# ── 7. Concurrent sessions — no state bleed ───────────────────────────────────


@pytest.mark.e2e
async def test_e2e_concurrent_sessions_dont_bleed_state(e2e_client):
    """
    Fire 3 sessions concurrently. Each has a different plan_tier.
    After 1 turn each, verify state didn't cross-contaminate between sessions.

    This tests both correctness under concurrency and that the DB
    writes are properly isolated per session_id.
    """
    # Create 3 sessions concurrently
    plan_tiers = ["free", "pro", "enterprise"]
    create_tasks = [
        e2e_client.post("/v1/sessions", json={"user_id": f"e2e_conc_{i}", "plan_tier": t})
        for i, t in enumerate(plan_tiers)
    ]
    responses = await asyncio.gather(*create_tasks)
    session_ids = [r.json()["session_id"] for r in responses]

    # Run one turn per session concurrently
    chat_tasks = [
        e2e_client.post(f"/v1/chat/{sid}", json={"content": "Hello"})
        for sid in session_ids
    ]
    chat_responses = await asyncio.gather(*chat_tasks)

    # All must succeed
    for i, r in enumerate(chat_responses):
        assert r.status_code == 200, f"Session {i} failed: {r.text}"

    # Verify each session's state independently
    from app.db.models import Session as SessionModel
    from app.srop.state import SessionState
    from app.settings import settings
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    engine = create_async_engine(settings.database_url, echo=False)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        for sid, expected_tier in zip(session_ids, plan_tiers):
            row = await db.get(SessionModel, sid)
            state = SessionState.from_db_dict(row.state)
            assert state.turn_count == 1, f"Session {sid} must have turn_count=1"
            assert state.plan_tier == expected_tier, (
                f"Session {sid}: expected plan_tier='{expected_tier}', got '{state.plan_tier}'"
            )
    await engine.dispose()


# ── 8. Error recovery ─────────────────────────────────────────────────────────


@pytest.mark.e2e
async def test_e2e_bad_session_returns_404(e2e_client):
    """Non-existent session_id must return 404, not 500."""
    resp = await e2e_client.post(
        "/v1/chat/completely-fake-session-xyz",
        json={"content": "hello"},
    )
    assert resp.status_code == 404
    body = resp.json()
    # Must be RFC7807 compliant
    assert "type" in body
    assert body["status"] == 404


@pytest.mark.e2e
async def test_e2e_stream_bad_session_returns_404(e2e_client):
    """Non-existent session_id on /stream must also return 404, not crash."""
    resp = await e2e_client.post(
        "/v1/chat/completely-fake-session-xyz/stream",
        json={"content": "hello"},
    )
    assert resp.status_code == 404


@pytest.mark.e2e
async def test_e2e_trace_not_found_returns_404(e2e_client):
    """Non-existent trace_id must return 404."""
    resp = await e2e_client.get("/v1/traces/nonexistent-trace-id")
    assert resp.status_code == 404
    assert resp.json()["status"] == 404
