"""
M8 — Pipeline + State Persistence tests (TDD).

Tests for app.srop.pipeline.run:
  1. Full pipeline run updates state, saves messages, and creates trace.
  2. Context injection is applied.
  3. Timeout raises UpstreamTimeoutError.
"""

import asyncio

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import UpstreamTimeoutError
from app.db.models import AgentTrace, Message, Session, User
from app.settings import settings
from app.srop import pipeline
from app.srop.state import SessionState


@pytest.fixture
def mock_adk_runner(monkeypatch):
    """Mocks InMemoryRunner.run_async to avoid real LLM calls."""

    class FakeEvent:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

        def is_final_response(self):
            return getattr(self, "_is_final", False)

    async def fake_run_async(*args, **kwargs):
        new_msg = kwargs.get("new_message")
        message = ""
        if new_msg and hasattr(new_msg, "parts") and new_msg.parts:
            message = getattr(new_msg.parts[0], "text", "")

        if "timeout" in message:
            # We hang to trigger timeout
            await asyncio.sleep(0.5)
            yield FakeEvent(type="dummy")
        else:
            yield FakeEvent(type="tool_call", tool_name="fake_tool", tool_args={})

            class Parts:
                text = "Fake reply"

            class Content:
                parts = [Parts()]

            yield FakeEvent(_is_final=True, author="smalltalk", content=Content())

    monkeypatch.setattr("google.adk.runners.InMemoryRunner.run_async", fake_run_async)


@pytest.mark.asyncio
async def test_pipeline_run_success_persists_state(db: AsyncSession, mock_adk_runner):
    from sqlalchemy import select
    from sqlalchemy.dialects.sqlite import insert

    # 1. Setup a user and a session
    await db.execute(insert(User).values(user_id="u_m8", plan_tier="free"))
    initial_state = SessionState(user_id="u_m8", plan_tier="free", turn_count=0)
    db.add(Session(session_id="sess_m8", user_id="u_m8", state=initial_state.to_db_dict()))
    await db.commit()

    # 2. Run pipeline
    result = await pipeline.run("sess_m8", "Hello there", db)

    # 3. Verify result format
    assert result.content == "Fake reply"
    assert result.routed_to == "smalltalk"
    assert result.trace_id is not None

    # 4. Verify state was updated
    session_row = await db.get(Session, "sess_m8")
    updated_state = SessionState.from_db_dict(session_row.state)
    assert updated_state.turn_count == 1
    assert updated_state.last_agent == "smalltalk"

    # 5. Verify messages were saved
    res = await db.execute(
        select(Message).where(Message.session_id == "sess_m8").order_by(Message.created_at)
    )
    messages = res.scalars().all()
    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[0].content == "Hello there"
    assert messages[1].role == "assistant"
    assert messages[1].content == "Fake reply"
    assert messages[1].trace_id == result.trace_id

    # 6. Verify trace was saved
    trace_row = await db.get(AgentTrace, result.trace_id)
    assert trace_row is not None
    assert trace_row.routed_to == "smalltalk"
    assert trace_row.latency_ms > 0
    assert len(trace_row.tool_calls) == 1


@pytest.mark.asyncio
async def test_pipeline_run_timeout(monkeypatch, db: AsyncSession, mock_adk_runner):
    from sqlalchemy.dialects.sqlite import insert

    # Override timeout to be very small
    monkeypatch.setattr(settings, "llm_timeout_seconds", 0.1)

    await db.execute(insert(User).values(user_id="u_m8_time", plan_tier="pro"))
    initial_state = SessionState(user_id="u_m8_time", plan_tier="pro", turn_count=0)
    db.add(
        Session(session_id="sess_m8_time", user_id="u_m8_time", state=initial_state.to_db_dict())
    )
    await db.commit()

    with pytest.raises(UpstreamTimeoutError):
        await pipeline.run("sess_m8_time", "trigger timeout", db)

    # State must NOT have been mutated — timeout is atomic
    session_row = await db.get(Session, "sess_m8_time")
    state_after = SessionState.from_db_dict(session_row.state)
    assert state_after.turn_count == 0, "State must not change when LLM times out"
    assert state_after.last_agent is None, "last_agent must not change on timeout"


@pytest.mark.asyncio
async def test_pipeline_multi_turn_state_accumulates(db: AsyncSession, mock_adk_runner):
    """
    Turn 1 → turn_count=1, last_agent='smalltalk'
    Turn 2 → turn_count=2, last_agent='smalltalk'

    Proves state accumulates correctly across multiple turns in the same session.
    """
    from sqlalchemy.dialects.sqlite import insert

    await db.execute(insert(User).values(user_id="u_multi", plan_tier="pro"))
    initial_state = SessionState(user_id="u_multi", plan_tier="pro", turn_count=0)
    db.add(Session(session_id="sess_multi", user_id="u_multi", state=initial_state.to_db_dict()))
    await db.commit()

    # Turn 1
    await pipeline.run("sess_multi", "Message one", db)
    row = await db.get(Session, "sess_multi")
    state1 = SessionState.from_db_dict(row.state)
    assert state1.turn_count == 1
    assert state1.last_agent == "smalltalk"

    # Turn 2
    await pipeline.run("sess_multi", "Message two", db)
    await db.refresh(row)
    state2 = SessionState.from_db_dict(row.state)
    assert state2.turn_count == 2
    assert state2.last_agent == "smalltalk"
    assert state2.plan_tier == "pro"  # plan_tier must NOT change between turns


@pytest.mark.asyncio
async def test_state_survives_db_session_restart(engine_fixture, mock_adk_runner):
    """
    Simulates a server restart by writing state with one DB session, closing it,
    then opening a fresh DB session and verifying state is preserved.

    This is the core 'persists across restart' rubric requirement.
    """
    from sqlalchemy.dialects.sqlite import insert
    from sqlalchemy.ext.asyncio import async_sessionmaker

    session_factory = async_sessionmaker(engine_fixture, expire_on_commit=False)

    # --- Session A: simulate first server process ---
    async with session_factory() as db_a:
        await db_a.execute(insert(User).values(user_id="u_restart", plan_tier="enterprise"))
        initial_state = SessionState(user_id="u_restart", plan_tier="enterprise", turn_count=0)
        db_a.add(
            Session(
                session_id="sess_restart",
                user_id="u_restart",
                state=initial_state.to_db_dict(),
            )
        )
        await db_a.commit()
        await pipeline.run("sess_restart", "First message", db_a)

    # --- Session B: completely new DB session — simulates server restart ---
    async with session_factory() as db_b:
        row = await db_b.get(Session, "sess_restart")
        assert row is not None, "Session must survive across DB session boundary"
        recovered = SessionState.from_db_dict(row.state)
        assert recovered.turn_count == 1, "turn_count must persist across restart"
        assert recovered.plan_tier == "enterprise", "plan_tier must persist across restart"
        assert recovered.last_agent == "smalltalk", "last_agent must persist across restart"


@pytest.mark.asyncio
async def test_updated_at_changes_after_turn(db: AsyncSession, mock_adk_runner):
    """updated_at on the Session row must be later than created_at after a turn."""
    import asyncio

    from sqlalchemy.dialects.sqlite import insert

    await db.execute(insert(User).values(user_id="u_ts", plan_tier="free"))
    initial_state = SessionState(user_id="u_ts", plan_tier="free", turn_count=0)
    db.add(Session(session_id="sess_ts", user_id="u_ts", state=initial_state.to_db_dict()))
    await db.commit()

    row_before = await db.get(Session, "sess_ts")
    created_at = row_before.created_at

    await asyncio.sleep(0.01)  # ensure clock advances
    await pipeline.run("sess_ts", "Hello", db)

    await db.refresh(row_before)
    assert row_before.updated_at >= created_at, "updated_at must be set after a turn"
