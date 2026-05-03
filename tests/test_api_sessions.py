"""
M4 — Sessions API tests (TDD).
(Note: M3 Error Handling was completed during M1 by registering the HelixError handler).

Tests for POST /v1/sessions:
  1. Success — creates user + session, returns 200 with session_id
  2. Idempotent user — same user_id twice upserts user, creates 2 distinct sessions
  3. Validation — missing user_id -> 422, invalid plan_tier -> 422
  4. DB State — verifies the DB actually contains the User and Session rows
"""

import pytest
from sqlalchemy import select

from app.db.models import Session, User
from app.srop.state import SessionState


class TestCreateSession:
    @pytest.mark.asyncio
    async def test_create_session_success(self, client):
        resp = await client.post("/v1/sessions", json={"user_id": "u_100", "plan_tier": "pro"})
        assert resp.status_code == 200
        data = resp.json()
        assert "session_id" in data
        assert data["user_id"] == "u_100"

        # session_id should be a uuid string, roughly 36 chars
        assert len(data["session_id"]) > 30

    @pytest.mark.asyncio
    async def test_create_session_defaults_to_free_tier(self, client, db):
        resp = await client.post("/v1/sessions", json={"user_id": "u_101"})
        assert resp.status_code == 200
        session_id = resp.json()["session_id"]

        # Verify in DB
        db_session = await db.get(Session, session_id)
        assert db_session is not None

        state = SessionState.from_db_dict(db_session.state)
        assert state.plan_tier == "free"

    @pytest.mark.asyncio
    async def test_user_is_upserted_idempotently(self, client, db):
        """Creating two sessions for the same user must not violate PK constraints."""
        # Session 1
        r1 = await client.post("/v1/sessions", json={"user_id": "u_102", "plan_tier": "enterprise"})
        assert r1.status_code == 200

        # Session 2 - same user
        r2 = await client.post("/v1/sessions", json={"user_id": "u_102", "plan_tier": "enterprise"})
        assert r2.status_code == 200

        sid1 = r1.json()["session_id"]
        sid2 = r2.json()["session_id"]
        assert sid1 != sid2

        # Verify exactly 1 user in DB
        res = await db.execute(select(User).where(User.user_id == "u_102"))
        users = res.scalars().all()
        assert len(users) == 1

    @pytest.mark.asyncio
    async def test_invalid_plan_tier_returns_422(self, client):
        resp = await client.post(
            "/v1/sessions", json={"user_id": "u_103", "plan_tier": "invalid_tier"}
        )
        # Pydantic validation should block it
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_user_id_returns_422(self, client):
        resp = await client.post("/v1/sessions", json={"plan_tier": "pro"})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_empty_user_id_returns_422(self, client):
        resp = await client.post("/v1/sessions", json={"user_id": "", "plan_tier": "pro"})
        assert resp.status_code == 422
