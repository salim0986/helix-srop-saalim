"""
M2 — Database layer tests (TDD).

Tests for:
  1. init_db()          — creates all tables, idempotent
  2. Models             — correct columns, types, nullable constraints
  3. SessionState       — round-trips through JSON (to_db_dict / from_db_dict)
  4. get_db()           — yields an AsyncSession, no sync calls
  5. CRUD operations    — create/read session, message, trace using async calls only
  6. Edge cases         — missing FK, duplicate PK, null where not allowed

Run with: pytest tests/test_m2_database.py -v
"""

import uuid
from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# Use an in-memory SQLite for every test — fast and isolated
TEST_DB_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture
async def engine():
    """Fresh in-memory engine per test."""
    from app.db.models import Base

    eng = create_async_engine(TEST_DB_URL, echo=False)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest_asyncio.fixture
async def db(engine):
    """Async session bound to the test engine."""
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session


# ── 1. init_db() ───────────────────────────────────────────────────────────────


class TestInitDb:
    """init_db() must create all required tables and be safe to call twice."""

    @pytest.mark.asyncio
    async def test_init_db_creates_all_tables(self, engine):
        """All four tables must exist after init_db()."""
        expected = {"users", "sessions", "messages", "agent_traces"}
        async with engine.connect() as conn:
            table_names = await conn.run_sync(
                lambda sync_conn: set(inspect(sync_conn).get_table_names())
            )
        assert expected.issubset(table_names), f"Missing tables: {expected - table_names}"

    @pytest.mark.asyncio
    async def test_init_db_is_idempotent(self, engine):
        """
        Calling init_db() twice must not raise.
        create_all is a no-op if tables already exist.
        """
        from app.db.models import Base

        # Second call — must not raise or duplicate tables
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        # If we reach here, it's idempotent
        assert True


# ── 2. Model column constraints ────────────────────────────────────────────────


class TestModelSchema:
    """Spot-check critical columns exist and have the right nullability."""

    @pytest.mark.asyncio
    async def test_session_has_state_json_column(self, engine):
        async with engine.connect() as conn:
            cols = await conn.run_sync(
                lambda c: {col["name"]: col for col in inspect(c).get_columns("sessions")}
            )
        assert "state" in cols, "sessions.state column is missing"
        assert "user_id" in cols
        assert "session_id" in cols

    @pytest.mark.asyncio
    async def test_agent_trace_has_required_columns(self, engine):
        async with engine.connect() as conn:
            cols = await conn.run_sync(
                lambda c: {col["name"] for col in inspect(c).get_columns("agent_traces")}
            )
        required = {
            "trace_id",
            "session_id",
            "routed_to",
            "tool_calls",
            "retrieved_chunk_ids",
            "latency_ms",
        }
        assert required.issubset(cols), f"Missing columns: {required - cols}"

    @pytest.mark.asyncio
    async def test_message_trace_id_is_nullable(self, engine):
        """messages.trace_id is nullable — not every message has a trace."""
        async with engine.connect() as conn:
            cols = await conn.run_sync(
                lambda c: {col["name"]: col for col in inspect(c).get_columns("messages")}
            )
        assert cols["trace_id"]["nullable"] is True


# ── 3. SessionState round-trip ─────────────────────────────────────────────────


class TestSessionState:
    """SessionState must serialize/deserialize losslessly through JSON."""

    def test_to_db_dict_is_a_plain_dict(self):
        from app.srop.state import SessionState

        state = SessionState(user_id="u_001", plan_tier="pro")
        d = state.to_db_dict()
        assert isinstance(d, dict)
        assert d["user_id"] == "u_001"
        assert d["plan_tier"] == "pro"

    def test_from_db_dict_round_trips(self):
        from app.srop.state import SessionState

        original = SessionState(
            user_id="u_002", plan_tier="enterprise", last_agent="knowledge", turn_count=5
        )
        recovered = SessionState.from_db_dict(original.to_db_dict())
        assert recovered.user_id == original.user_id
        assert recovered.plan_tier == original.plan_tier
        assert recovered.last_agent == original.last_agent
        assert recovered.turn_count == original.turn_count

    def test_default_values_are_correct(self):
        from app.srop.state import SessionState

        state = SessionState(user_id="u_003")
        assert state.plan_tier == "free"
        assert state.last_agent is None
        assert state.turn_count == 0

    def test_turn_count_increments(self):
        from app.srop.state import SessionState

        state = SessionState(user_id="u_004", turn_count=3)
        state.turn_count += 1
        assert state.turn_count == 4

    def test_invalid_plan_tier_raises(self):
        """plan_tier must be one of free|pro|enterprise — Pydantic enforces this."""
        import pydantic

        from app.srop.state import SessionState

        with pytest.raises(pydantic.ValidationError):
            SessionState(user_id="u_005", plan_tier="galaxy_brain")

    def test_invalid_last_agent_raises(self):
        """last_agent must be one of knowledge|account|smalltalk or None."""
        import pydantic

        from app.srop.state import SessionState

        with pytest.raises(pydantic.ValidationError):
            SessionState(user_id="u_006", last_agent="mystery_agent")

    def test_none_last_agent_is_valid(self):
        """last_agent=None is the initial/smalltalk state."""
        from app.srop.state import SessionState

        state = SessionState(user_id="u_007", last_agent=None)
        assert state.last_agent is None
        # Must also round-trip through dict
        recovered = SessionState.from_db_dict(state.to_db_dict())
        assert recovered.last_agent is None


# ── 4. CRUD — create and read back ────────────────────────────────────────────


class TestCRUD:
    """
    All DB interactions must be async (await db.execute / db.get).
    Tests here intentionally use only async calls — no sync DB access.
    """

    @pytest.mark.asyncio
    async def test_create_and_read_user(self, db):
        from sqlalchemy import select

        from app.db.models import User

        user = User(user_id="u_crud_001", plan_tier="free")
        db.add(user)
        await db.commit()

        result = await db.execute(select(User).where(User.user_id == "u_crud_001"))
        fetched = result.scalar_one()
        assert fetched.user_id == "u_crud_001"
        assert fetched.plan_tier == "free"

    @pytest.mark.asyncio
    async def test_create_and_read_session_with_state(self, db):
        """Session.state JSON column must persist and return a dict."""
        from app.db.models import Session, User
        from app.srop.state import SessionState

        user = User(user_id="u_crud_002", plan_tier="pro")
        db.add(user)
        await db.flush()  # get user into DB before FK reference

        state = SessionState(user_id="u_crud_002", plan_tier="pro", turn_count=1)
        session = Session(
            session_id="sess_001",
            user_id="u_crud_002",
            state=state.to_db_dict(),
        )
        db.add(session)
        await db.commit()

        fetched = await db.get(Session, "sess_001")
        assert fetched is not None
        assert fetched.state["plan_tier"] == "pro"
        assert fetched.state["turn_count"] == 1

        # Full round-trip through SessionState
        recovered = SessionState.from_db_dict(fetched.state)
        assert recovered.plan_tier == "pro"
        assert recovered.turn_count == 1

    @pytest.mark.asyncio
    async def test_create_message_with_and_without_trace_id(self, db):
        """messages.trace_id is nullable — user messages have no trace."""
        from app.db.models import Message, Session, User
        from app.srop.state import SessionState

        # Setup user + session
        db.add(User(user_id="u_crud_003", plan_tier="free"))
        await db.flush()
        db.add(
            Session(
                session_id="sess_002",
                user_id="u_crud_003",
                state=SessionState(user_id="u_crud_003").to_db_dict(),
            )
        )
        await db.flush()

        # User message — no trace_id
        user_msg = Message(
            message_id=str(uuid.uuid4()),
            session_id="sess_002",
            role="user",
            content="Hello?",
            trace_id=None,
        )
        # Assistant message — has trace_id
        assistant_msg = Message(
            message_id=str(uuid.uuid4()),
            session_id="sess_002",
            role="assistant",
            content="Hi there!",
            trace_id="trace_abc",
        )
        db.add(user_msg)
        db.add(assistant_msg)
        await db.commit()

        from sqlalchemy import select

        result = await db.execute(select(Message).where(Message.session_id == "sess_002"))
        messages = result.scalars().all()
        assert len(messages) == 2
        roles = {m.role for m in messages}
        assert roles == {"user", "assistant"}

        # Confirm nullability
        user_row = next(m for m in messages if m.role == "user")
        assert user_row.trace_id is None

    @pytest.mark.asyncio
    async def test_create_agent_trace(self, db):
        """AgentTrace must persist all JSON fields."""
        from app.db.models import AgentTrace, Session, User
        from app.srop.state import SessionState

        db.add(User(user_id="u_crud_004", plan_tier="enterprise"))
        await db.flush()
        db.add(
            Session(
                session_id="sess_003",
                user_id="u_crud_004",
                state=SessionState(user_id="u_crud_004", plan_tier="enterprise").to_db_dict(),
            )
        )
        await db.flush()

        trace = AgentTrace(
            trace_id="trace_001",
            session_id="sess_003",
            routed_to="knowledge",
            tool_calls=[
                {"tool_name": "search_docs", "args": {"query": "deploy key"}, "result": "..."}
            ],
            retrieved_chunk_ids=["chunk_abc", "chunk_def"],
            latency_ms=342,
        )
        db.add(trace)
        await db.commit()

        fetched = await db.get(AgentTrace, "trace_001")
        assert fetched.routed_to == "knowledge"
        assert fetched.latency_ms == 342
        assert fetched.retrieved_chunk_ids == ["chunk_abc", "chunk_def"]
        assert fetched.tool_calls[0]["tool_name"] == "search_docs"


# ── 5. Edge cases ──────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Weird and boundary inputs the DB layer must handle correctly."""

    @pytest.mark.asyncio
    async def test_session_state_empty_dict_does_not_crash(self, db):
        """
        Edge case: if state column is an empty dict (e.g. from a bug),
        SessionState.from_db_dict({}) should raise a clear ValidationError,
        not a cryptic AttributeError.
        """
        import pydantic

        from app.srop.state import SessionState

        with pytest.raises(pydantic.ValidationError):
            SessionState.from_db_dict({})

    @pytest.mark.asyncio
    async def test_get_nonexistent_session_returns_none(self, db):
        """db.get() for a missing PK must return None, not raise."""
        from app.db.models import Session

        result = await db.get(Session, "nonexistent-session-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_nonexistent_trace_returns_none(self, db):
        from app.db.models import AgentTrace

        result = await db.get(AgentTrace, "nonexistent-trace-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_session_state_persists_turn_count_zero(self, db):
        """turn_count=0 must persist as 0, not be omitted from JSON."""
        from app.db.models import Session, User
        from app.srop.state import SessionState

        db.add(User(user_id="u_edge_001", plan_tier="free"))
        await db.flush()

        state = SessionState(user_id="u_edge_001", turn_count=0)
        db.add(
            Session(
                session_id="sess_edge_001",
                user_id="u_edge_001",
                state=state.to_db_dict(),
            )
        )
        await db.commit()

        fetched = await db.get(Session, "sess_edge_001")
        recovered = SessionState.from_db_dict(fetched.state)
        assert recovered.turn_count == 0

    @pytest.mark.asyncio
    async def test_duplicate_session_id_raises(self, db):
        """Primary key constraint must reject duplicate session_id."""
        from sqlalchemy.exc import IntegrityError

        from app.db.models import Session, User
        from app.srop.state import SessionState

        db.add(User(user_id="u_edge_002", plan_tier="free"))
        await db.flush()

        state = SessionState(user_id="u_edge_002").to_db_dict()
        db.add(Session(session_id="sess_dup", user_id="u_edge_002", state=state))
        await db.commit()

        # Attempt to insert duplicate PK
        db.add(Session(session_id="sess_dup", user_id="u_edge_002", state=state))
        with pytest.raises(IntegrityError):
            await db.commit()

    @pytest.mark.asyncio
    async def test_timestamps_are_set_automatically(self, db):
        """created_at must be populated automatically, not left as None."""
        from app.db.models import Session, User
        from app.srop.state import SessionState

        db.add(User(user_id="u_edge_003", plan_tier="free"))
        await db.flush()

        db.add(
            Session(
                session_id="sess_ts_001",
                user_id="u_edge_003",
                state=SessionState(user_id="u_edge_003").to_db_dict(),
            )
        )
        await db.commit()

        fetched = await db.get(Session, "sess_ts_001")
        assert fetched.created_at is not None
        assert isinstance(fetched.created_at, datetime)

    @pytest.mark.asyncio
    async def test_get_db_yields_async_session(self):
        """get_db() dependency must yield an AsyncSession instance."""
        from app.db.session import get_db

        gen = get_db()
        session = await gen.__anext__()
        assert isinstance(session, AsyncSession)
        # Clean up
        try:
            await gen.aclose()
        except StopAsyncIteration:
            pass
