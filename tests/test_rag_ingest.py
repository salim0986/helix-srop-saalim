"""
M5 — RAG Ingest tests (TDD).

Tests for app.rag.ingest:
  1. extract_frontmatter — with and without YAML frontmatter.
  2. chunk_by_heading — splits on headers, skips empty, sub-chunks > 800 chars.
  3. make_chunk_id — deterministic SHA256 IDs.
  4. embed_texts — handles ResourceExhausted (rate limits) by sleeping and retrying.
"""

import pytest

from app.rag import ingest


class TestRAGIngestHelpers:
    def test_extract_frontmatter_with_yaml(self):
        text = '---\ntitle: "Test Doc"\nauthor: "Admin"\n---\n# Actual Content\nThis is the body.'

        metadata, body = ingest.extract_frontmatter(text)
        assert metadata == {"title": "Test Doc", "author": "Admin"}
        assert body.strip() == "# Actual Content\nThis is the body."

    def test_extract_frontmatter_without_yaml(self):
        text = "# Just Content\nNo frontmatter here."
        metadata, body = ingest.extract_frontmatter(text)
        assert metadata == {}
        assert body == text

    def test_chunk_by_heading_basic(self):
        text = "## Intro\nWelcome to the docs.\n### Details\nHere are details.\n## Outro\nGoodbye."
        chunks = ingest.chunk_by_heading(text)
        assert len(chunks) == 3
        assert "## Intro" in chunks[0]
        assert "### Details" in chunks[1]
        assert "## Outro" in chunks[2]

    def test_chunk_by_heading_skips_empty(self):
        text = "## Intro\n        \n## \n        \n## Outro\nGoodbye."
        chunks = ingest.chunk_by_heading(text)
        # The empty heading "## " should be skipped if it has no real text
        assert len(chunks) == 2

    def test_chunk_by_heading_sub_chunks_long_text(self):
        # Create a text with a single heading but > 800 chars
        long_sentence = "This is a very long sentence that just keeps going to take up space. " * 10
        text = f"## Long Section\n{long_sentence}{long_sentence}"
        assert len(text) > 800

        chunks = ingest.chunk_by_heading(text, max_chars=800)
        # Should be broken into multiple chunks
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 800

    def test_make_chunk_id(self):
        id1 = ingest.make_chunk_id("docs/guide.md", 0)
        id2 = ingest.make_chunk_id("docs/guide.md", 0)
        id3 = ingest.make_chunk_id("docs/guide.md", 1)

        assert id1.startswith("chunk_")
        assert len(id1) == 6 + 16  # "chunk_" + 16 chars of hash
        assert id1 == id2
        assert id1 != id3

    @pytest.mark.asyncio
    async def test_embed_texts_retry_on_resource_exhausted(self, monkeypatch):
        # We mock the genai API to raise ResourceExhausted once, then succeed
        from google.api_core.exceptions import ResourceExhausted

        call_count = 0

        async def mock_embed(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ResourceExhausted("Rate limited!")
            return [[0.1, 0.2, 0.3]]

        monkeypatch.setattr(ingest, "_call_embed_api", mock_embed)

        async def fast_sleep(x):
            pass

        monkeypatch.setattr("asyncio.sleep", fast_sleep)

        result = await ingest.embed_texts(["test text"], "retrieval_document")
        assert call_count == 2
        assert result == [[0.1, 0.2, 0.3]]
