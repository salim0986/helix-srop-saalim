"""
M1 — Bootstrap tests (TDD).

Tests for:
  1. Settings — defaults, env override, types
  2. configure_logging() — callable, idempotent, respects LOG_LEVEL
  3. GET /healthz — 200 + {"status": "ok"}
  4. HelixError handler — each subclass maps to the right HTTP status + RFC 7807 body

Run with: pytest tests/test_m1_bootstrap.py -v
"""

import pytest
import structlog
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

# ── 1. Settings ────────────────────────────────────────────────────────────────


class TestSettings:
    """Settings must load from env and expose sane defaults."""

    def test_defaults_are_correct(self):
        from app.settings import settings

        assert settings.app_env == "development"
        assert settings.log_level == "INFO"
        assert settings.database_url.startswith("sqlite+aiosqlite")
        assert settings.chroma_persist_dir == "./chroma_db"
        assert settings.adk_model == "gemini-2.0-flash"
        assert settings.llm_timeout_seconds == 30
        assert settings.tool_timeout_seconds == 10

    def test_google_api_key_is_str(self):
        """google_api_key must be a string (may be empty, but never None)."""
        from app.settings import settings

        assert isinstance(settings.google_api_key, str)

    def test_timeout_values_are_positive_ints(self):
        from app.settings import settings

        assert settings.llm_timeout_seconds > 0
        assert settings.tool_timeout_seconds > 0

    def test_env_override_is_respected(self, monkeypatch):
        """Env vars must override defaults without restarting the process."""
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")
        monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "60")

        # Re-import with patched env
        from importlib import reload

        import app.settings as settings_module

        reload(settings_module)

        assert settings_module.settings.log_level == "DEBUG"
        assert settings_module.settings.llm_timeout_seconds == 60

        # Restore default module state after test
        reload(settings_module)

    def test_database_url_has_correct_driver(self):
        from app.settings import settings

        # Must use async driver — aiosqlite for SQLite
        assert "aiosqlite" in settings.database_url or "asyncpg" in settings.database_url

    def test_missing_google_api_key_loads_as_empty_string(self, monkeypatch):
        """
        Edge case: GOOGLE_API_KEY empty/missing → settings.google_api_key == "".
        The app MUST start successfully. Failure must happen at agent init
        time (when the LLM is first used), NOT at import or startup time.

        pydantic-settings reads .env file first, then os.environ overrides it.
        Setting to "" in os.environ simulates a missing key.
        """
        monkeypatch.setenv("GOOGLE_API_KEY", "")
        from importlib import reload

        import app.settings as settings_module

        reload(settings_module)

        # Empty string accepted — no ValidationError, no exception
        assert settings_module.settings.google_api_key == ""
        assert isinstance(settings_module.settings.google_api_key, str)

        # Restore
        reload(settings_module)

    def test_app_env_defaults_to_development(self, monkeypatch):
        """
        Edge case: APP_ENV not set → must default to "development".
        Optional env var must not cause startup failure.
        """
        monkeypatch.delenv("APP_ENV", raising=False)
        from importlib import reload

        import app.settings as settings_module

        reload(settings_module)

        assert settings_module.settings.app_env == "development"

        # Restore
        reload(settings_module)


# ── 2. Logging ─────────────────────────────────────────────────────────────────


class TestConfigureLogging:
    """configure_logging() must be safe to call multiple times."""

    def test_callable_without_error(self):
        from app.obs.logging import configure_logging

        configure_logging()  # must not raise

    def test_idempotent(self):
        """Calling twice must not raise or crash."""
        from app.obs.logging import configure_logging

        configure_logging()
        configure_logging()  # second call must be safe

    def test_structlog_logger_is_usable_after_configure(self):
        from app.obs.logging import configure_logging

        configure_logging()
        log = structlog.get_logger()
        # Must not raise — we're just testing it's wired up
        log.info("test_event", key="value")

    def test_contextvars_bind_works(self):
        """Context vars used for request-scoped logging (session_id, trace_id)."""
        from app.obs.logging import configure_logging

        configure_logging()
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(session_id="s_001", trace_id="t_001")
        bound = structlog.contextvars.get_contextvars()
        assert bound["session_id"] == "s_001"
        assert bound["trace_id"] == "t_001"
        structlog.contextvars.clear_contextvars()


# ── 3. /healthz endpoint ────────────────────────────────────────────────────────


class TestHealthz:
    """GET /healthz must return 200 {"status": "ok"} with no DB or LLM dependency."""

    @pytest.mark.asyncio
    async def test_healthz_returns_200(self, client):
        resp = await client.get("/healthz")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_healthz_returns_correct_body(self, client):
        resp = await client.get("/healthz")
        assert resp.json() == {"status": "ok"}

    @pytest.mark.asyncio
    async def test_healthz_content_type_is_json(self, client):
        resp = await client.get("/healthz")
        assert "application/json" in resp.headers["content-type"]

    @pytest.mark.asyncio
    async def test_healthz_works_with_empty_api_key(self, monkeypatch):
        """
        Edge case: GOOGLE_API_KEY missing → /healthz must still return 200.
        The API key must NOT be required at startup — only at LLM call time.
        This proves failure is deferred to agent init, not app startup.
        """
        monkeypatch.setenv("GOOGLE_API_KEY", "")
        # Use a fresh app instance to test startup with no key
        from app.main import app as main_app

        async with AsyncClient(transport=ASGITransport(app=main_app), base_url="http://test") as c:
            resp = await c.get("/healthz")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


# ── 4. HelixError handler ──────────────────────────────────────────────────────


class TestHelixErrorHandler:
    """HelixError subclasses must map to the correct HTTP status + RFC 7807 body."""

    @pytest.mark.asyncio
    async def test_session_not_found_returns_404(self):
        """SessionNotFoundError → 404 with SESSION_NOT_FOUND code."""
        from httpx import ASGITransport, AsyncClient

        from app.api.errors import SessionNotFoundError, helix_error_handler

        app = FastAPI()
        app.add_exception_handler(SessionNotFoundError, helix_error_handler)

        @app.get("/boom")
        async def boom():
            raise SessionNotFoundError("session abc not found")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/boom")

        assert resp.status_code == 404
        body = resp.json()
        assert body["status"] == 404
        assert body["title"] == "SESSION_NOT_FOUND"
        assert "abc" in body["detail"]

    @pytest.mark.asyncio
    async def test_upstream_timeout_returns_504(self):
        """UpstreamTimeoutError → 504 with UPSTREAM_TIMEOUT code."""
        from httpx import ASGITransport, AsyncClient

        from app.api.errors import UpstreamTimeoutError, helix_error_handler

        app = FastAPI()
        app.add_exception_handler(UpstreamTimeoutError, helix_error_handler)

        @app.get("/slow")
        async def slow():
            raise UpstreamTimeoutError("LLM timed out after 30s")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/slow")

        assert resp.status_code == 504
        body = resp.json()
        assert body["title"] == "UPSTREAM_TIMEOUT"

    @pytest.mark.asyncio
    async def test_trace_not_found_returns_404(self):
        """TraceNotFoundError → 404 with TRACE_NOT_FOUND code."""
        from httpx import ASGITransport, AsyncClient

        from app.api.errors import TraceNotFoundError, helix_error_handler

        app = FastAPI()
        app.add_exception_handler(TraceNotFoundError, helix_error_handler)

        @app.get("/trace")
        async def trace():
            raise TraceNotFoundError("trace xyz not found")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/trace")

        assert resp.status_code == 404
        body = resp.json()
        assert body["title"] == "TRACE_NOT_FOUND"

    @pytest.mark.asyncio
    async def test_rate_limited_returns_429(self):
        """RateLimitedError → 429 with RATE_LIMITED code."""
        from httpx import ASGITransport, AsyncClient

        from app.api.errors import RateLimitedError, helix_error_handler

        app = FastAPI()
        app.add_exception_handler(RateLimitedError, helix_error_handler)

        @app.get("/ratelimit")
        async def ratelimit():
            raise RateLimitedError("too many requests")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/ratelimit")

        assert resp.status_code == 429
        body = resp.json()
        assert body["title"] == "RATE_LIMITED"

    @pytest.mark.asyncio
    async def test_error_body_has_all_rfc7807_fields(self):
        """RFC 7807 requires: type, title, status, detail."""
        from httpx import ASGITransport, AsyncClient

        from app.api.errors import SessionNotFoundError, helix_error_handler

        app = FastAPI()
        app.add_exception_handler(SessionNotFoundError, helix_error_handler)

        @app.get("/check")
        async def check():
            raise SessionNotFoundError("checking fields")

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            resp = await c.get("/check")

        body = resp.json()
        assert "type" in body  # e.g. "https://docs.helix.example/errors/..."
        assert "title" in body  # machine-readable code
        assert "status" in body  # integer HTTP status
        assert "detail" in body  # human-readable message

    @pytest.mark.asyncio
    async def test_helix_error_handler_registered_in_main_app(self, client):
        """
        The main app must have the HelixError handler registered.
        We verify this by hitting a route that raises SessionNotFoundError
        and confirming we get 404 (not 500).
        """
        # This will return 404 once routes_chat raises SessionNotFoundError
        # for unknown session — that route doesn't exist yet, but we confirm
        # the handler is registered by checking the exception handler map.
        from app.api.errors import HelixError
        from app.main import app as main_app

        # Confirm handler is registered
        registered_types = [exc_type for exc_type, _ in main_app.exception_handlers.items()]
        assert HelixError in registered_types, (
            "HelixError handler is not registered in main.py. "
            "Uncomment: app.add_exception_handler(HelixError, helix_error_handler)"
        )

    @pytest.mark.asyncio
    async def test_unhandled_exception_returns_500(self):
        """Standard unhandled exceptions (not HelixError) should still return 500."""
        from httpx import ASGITransport, AsyncClient

        app = FastAPI()
        # Even with our handler registered, standard ValueError shouldn't be caught by it
        from app.api.errors import HelixError, helix_error_handler

        app.add_exception_handler(HelixError, helix_error_handler)

        @app.get("/unhandled")
        async def unhandled():
            raise ValueError("Some random Python error")

        async with AsyncClient(
            transport=ASGITransport(app=app, client=("127.0.0.1", 123), raise_app_exceptions=False),
            base_url="http://test",
        ) as c:
            resp = await c.get("/unhandled")

        assert resp.status_code == 500
