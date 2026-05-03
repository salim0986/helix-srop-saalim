"""
E2E-specific conftest — isolated from the unit test conftest.

This runs BEFORE the global conftest in the same directory.
We intentionally do NOT override GOOGLE_API_KEY here so the real key
(loaded from .env by the shell before pytest starts) is preserved.

The E2E suite reads directly from os.environ and uses the real
SQLite database and ChromaDB — no in-memory overrides.
"""
# This file is intentionally minimal — do not add fixtures here
# that would interfere with the live API key set in the shell environment.
