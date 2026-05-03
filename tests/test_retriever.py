"""
M6 — search_docs Tool tests (TDD).

Tests for app.agents.tools.search_docs:
  1. search_docs_returns_valid_chunks (mocked ChromaDB)
  2. handles empty collection
  3. respects product_area filter
  4. handles threshold filtering
"""

import pytest

from app.agents.tools.search_docs import DocChunk, search_docs


class FakeCollection:
    def __init__(self, result_dict):
        self.result_dict = result_dict

    def query(self, query_embeddings, n_results, where=None):
        return self.result_dict


@pytest.fixture
def mock_chroma_collection(monkeypatch):
    # Mock ingest.embed_texts (patch the imported reference!)
    async def fake_embed(texts, task_type):
        assert task_type == "retrieval_query"
        return [[0.1, 0.2, 0.3]] * len(texts)

    monkeypatch.setattr("app.agents.tools.search_docs.embed_texts", fake_embed)

    # We will override get_collection per test, but provide a default
    def get_fake_collection():
        fake_result = {
            "ids": [["chunk_abc123"]],
            "distances": [[0.2]],
            "documents": [["Deploy key docs..."]],
            "metadatas": [[{"source": "deploy-keys.md", "product_area": "security"}]],
        }
        return FakeCollection(fake_result)

    monkeypatch.setattr("app.agents.tools.search_docs.get_collection", get_fake_collection)


@pytest.mark.asyncio
async def test_search_docs_returns_valid_chunks(mock_chroma_collection):
    results = await search_docs("rotate deploy key", k=3)
    assert len(results) == 1
    assert isinstance(results[0], DocChunk)
    assert results[0].chunk_id == "chunk_abc123"
    # distance 0.2 means score 0.8
    assert results[0].score == 0.8
    assert results[0].content == "Deploy key docs..."
    assert results[0].metadata["source"] == "deploy-keys.md"


@pytest.mark.asyncio
async def test_search_docs_empty_collection(monkeypatch, mock_chroma_collection):
    def get_empty_collection():
        return FakeCollection(
            {"ids": [[]], "distances": [[]], "documents": [[]], "metadatas": [[]]}
        )

    monkeypatch.setattr("app.agents.tools.search_docs.get_collection", get_empty_collection)

    results = await search_docs("anything")
    assert results == []


@pytest.mark.asyncio
async def test_search_docs_filters_below_threshold(monkeypatch, mock_chroma_collection):
    def get_bad_collection():
        return FakeCollection(
            {
                "ids": [["chunk_bad"]],
                "distances": [[0.8]],  # score 0.2, which is below 0.3 threshold
                "documents": [["Irrelevant"]],
                "metadatas": [[{}]],
            }
        )

    monkeypatch.setattr("app.agents.tools.search_docs.get_collection", get_bad_collection)

    results = await search_docs("anything")
    assert results == []


@pytest.mark.asyncio
async def test_search_docs_with_product_area_filter(monkeypatch, mock_chroma_collection):
    # Just checking it doesn't crash and passes `where` correctly
    class AssertingCollection:
        def query(self, query_embeddings, n_results, where=None):
            assert where == {"product_area": "security"}
            return {"ids": [[]], "distances": [[]], "documents": [[]], "metadatas": [[]]}

    monkeypatch.setattr(
        "app.agents.tools.search_docs.get_collection", lambda: AssertingCollection()
    )

    await search_docs("anything", product_area="security")
