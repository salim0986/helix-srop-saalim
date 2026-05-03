"""
Test fixtures.

Key fixtures:
- `client`: async test client with in-memory SQLite DB
- `mock_adk`: patches the ADK root agent so tests don't hit the real LLM
- `seeded_db`: DB with a test user and session pre-created
"""

import os

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# MUST set before app imports so ADK LlmAgent doesn't crash on init
if not os.environ.get("RUNNING_E2E"):
    os.environ["GOOGLE_API_KEY"] = "dummy_for_tests"

from app.db.models import Base
from app.db.session import get_db
from app.main import app

TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

test_engine = create_async_engine(TEST_DATABASE_URL, echo=False)
TestSessionLocal = async_sessionmaker(test_engine, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True)
async def setup_test_db():
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def db() -> AsyncSession:
    async with TestSessionLocal() as session:
        yield session


@pytest_asyncio.fixture
async def engine_fixture():
    """
    A per-test engine whose tables persist for the entire test function.

    Unlike the global test_engine (which drops+recreates per test via autouse),
    this fixture exposes the engine directly so tests can open MULTIPLE separate
    db sessions against the same in-memory DB — simulating a server restart.
    """
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def client(db):
    """Async test client with DB overridden to in-memory SQLite."""
    app.dependency_overrides[get_db] = lambda: db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def mock_adk(monkeypatch):
    """
    Patch the ADK pipeline so tests don't call the real LLM.

    TODO for candidate: patch at the ADK boundary (not at the HTTP layer).
    The mock should:
    1. Accept a user message
    2. Return a canned response with a specified routed_to value
    3. Allow tests to assert which sub-agent was called

    Example:
        def mock_run(session_id, message, db):
            if "rotate" in message.lower():
                return PipelineResult(
                    content="To rotate a deploy key...",
                    routed_to="knowledge",
                    trace_id="test-trace-001",
                )
            ...

        monkeypatch.setattr("app.srop.pipeline.run", mock_run)
    """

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
            message = getattr(new_msg.parts[0], "text", "").lower()

        class Parts:
            pass

        p = Parts()
        p.text = (
            "Here is your pro plan status..." if "plan tier" in message else "Rotate your key..."
        )

        class Content:
            parts = [p]

        yield FakeEvent(
            type="tool_call", tool_name="search_docs", tool_args={"query": "deploy key"}
        )
        yield FakeEvent(
            type="tool_result",
            tool_name="search_docs",
            tool_result=[{"chunk_id": "mock_chunk_123"}],
        )
        yield FakeEvent(
            _is_final=True,
            author="knowledge" if "rotate" in message else "account",
            content=Content(),
        )

    monkeypatch.setattr("google.adk.runners.InMemoryRunner.run_async", fake_run_async)
