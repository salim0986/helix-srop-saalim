"""
search_docs tool — used by KnowledgeAgent.

Queries the vector store for relevant documentation chunks.
Returns chunk IDs, scores, and content so the agent can cite sources.

TODO for candidate: implement this tool.
Wire it to your chosen vector store (Chroma, LanceDB, FAISS, etc.).
"""
import asyncio
from dataclasses import dataclass

import chromadb

from app.rag.ingest import embed_texts
from app.settings import settings


@dataclass
class DocChunk:
    chunk_id: str
    score: float
    content: str
    metadata: dict  # e.g. {"product_area": "security", "source": "deploy-keys.md"}


def get_collection():
    """Get the chroma collection (sync). Separated for mocking."""
    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return client.get_or_create_collection(
        name="helix_docs",
        metadata={"hnsw:space": "cosine"},
    )


async def search_docs(query: str, k: int = 5, product_area: str | None = None) -> list[DocChunk]:
    """
    Search the vector store for top-k relevant chunks.
    
    Args:
        query: natural language query from the user
        k: number of chunks to return
        product_area: optional metadata filter
    """
    # 1. Embed query (using retrieval_query task type per Google API docs)
    query_embeddings = await embed_texts([query], "retrieval_query")
    if not query_embeddings:
        return []
        
    query_embedding = query_embeddings[0]
    
    # 2. Query Chroma
    collection = get_collection()
    
    where_filter = None
    if product_area:
        where_filter = {"product_area": product_area}

    def _query():
        return collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_filter
        )
        
    results = await asyncio.to_thread(_query)
    
    # 3. Format results
    if not results or not results.get("ids") or not results["ids"][0]:
        return []
        
    ids = results["ids"][0]
    distances = results["distances"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    
    chunks = []
    for i in range(len(ids)):
        distance = distances[i]
        # Cosine similarity is roughly 1 - distance
        score = max(0.0, min(1.0, round(1.0 - distance, 4)))
        
        # Apply quality threshold
        if score >= 0.3:
            chunks.append(DocChunk(
                chunk_id=ids[i],
                score=score,
                content=documents[i],
                metadata=metadatas[i] or {}
            ))
            
    # Sort descending by score
    chunks.sort(key=lambda c: c.score, reverse=True)
    return chunks
