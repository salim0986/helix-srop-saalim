"""
M5 — Pipeline Core & State Loading tests (TDD).

Tests for POST /v1/chat/{session_id} and pipeline.run():
  1. Invalid session_id returns 404 (SessionNotFoundError).
  2. Missing state raises exception (handled as 500).
  3. Valid session successfully extracts SessionState and returns PipelineResult stub.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Session, User
from app.srop import pipeline
from app.srop.state import SessionState


class TestPipelineCore:
    @pytest.mark.asyncio
    async def test_chat_invalid_session_returns_404(self, client):
        resp = await client.post("/v1/chat/bad-session-id", json={"content": "hello"})
        assert resp.status_code == 404
        assert resp.json()["title"] == "SESSION_NOT_FOUND"

    @pytest.mark.asyncio
    async def test_pipeline_run_raises_session_not_found(self, db: AsyncSession):
        from app.api.errors import SessionNotFoundError

        with pytest.raises(SessionNotFoundError) as exc:
            await pipeline.run("bad-session-id", "hello", db)
        assert "bad-session-id" in str(exc.value)

    @pytest.mark.asyncio
    async def test_chat_valid_session_stub_success(self, client, db: AsyncSession, monkeypatch):
        # Mock runner for integration
        class FakeEvent:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

            def is_final_response(self):
                return getattr(self, "_is_final", False)

        async def fake_run_async(*args, **kwargs):
            class Parts:
                text = "Fake reply"

            class Content:
                parts = [Parts()]

            yield FakeEvent(_is_final=True, author="knowledge", content=Content())

        monkeypatch.setattr("google.adk.runners.InMemoryRunner.run_async", fake_run_async)

        # 1. Setup a user and a session in the DB
        from sqlalchemy.dialects.sqlite import insert

        # Insert user
        await db.execute(insert(User).values(user_id="u_m5", plan_tier="pro"))
        # Insert session
        state = SessionState(user_id="u_m5", plan_tier="pro")
        db.add(Session(session_id="sess_m5", user_id="u_m5", state=state.to_db_dict()))
        await db.commit()

        # 2. Hit the endpoint
        resp = await client.post("/v1/chat/sess_m5", json={"content": "ping"})
        assert resp.status_code == 200

        data = resp.json()
        assert "reply" in data
        assert "trace_id" in data
        # For M5, we expect the stub response to return a static routed_to and message
        assert data["routed_to"] == "knowledge" or data["routed_to"] == "smalltalk"
