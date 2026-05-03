"""
M9 — Traces Route tests (TDD).

Tests for GET /v1/traces/{trace_id}:
  1. Valid trace returns fully populated TraceResponse.
  2. Invalid trace raises TraceNotFoundError (404).
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession


@pytest.mark.asyncio
async def test_get_trace_success(client, db: AsyncSession):
    from sqlalchemy.dialects.sqlite import insert

    from app.db.models import AgentTrace, Session, User
    from app.srop.state import SessionState

    # Setup dependencies
    await db.execute(insert(User).values(user_id="u_trace", plan_tier="free"))
    db.add(
        Session(
            session_id="sess_trace",
            user_id="u_trace",
            state=SessionState(user_id="u_trace").to_db_dict(),
        )
    )

    # Insert a fake trace
    trace_id = "trace_12345"
    db.add(
        AgentTrace(
            trace_id=trace_id,
            session_id="sess_trace",
            routed_to="knowledge_agent",
            tool_calls=[{"tool_name": "search_docs", "args": {"query": "test"}}],
            retrieved_chunk_ids=["chunk_abc123"],
            latency_ms=1234,
        )
    )
    await db.commit()

    resp = await client.get(f"/v1/traces/{trace_id}")
    assert resp.status_code == 200

    data = resp.json()
    assert data["trace_id"] == trace_id
    assert data["session_id"] == "sess_trace"
    assert data["routed_to"] == "knowledge_agent"
    assert data["latency_ms"] == 1234
    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["tool_name"] == "search_docs"
    assert data["tool_calls"][0]["args"] == {"query": "test"}
    assert data["retrieved_chunk_ids"] == ["chunk_abc123"]


@pytest.mark.asyncio
async def test_get_trace_not_found(client):
    resp = await client.get("/v1/traces/does_not_exist")
    assert resp.status_code == 404
    assert resp.json()["title"] == "TRACE_NOT_FOUND"
