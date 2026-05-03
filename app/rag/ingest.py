"""
RAG Ingest pipeline.

Usage:
  python -m app.rag.ingest --path docs/
"""
import argparse
import asyncio
import hashlib
import os
import re
from pathlib import Path
from typing import Tuple

import chromadb
import yaml
from google import genai
from google.api_core.exceptions import ResourceExhausted

from app.settings import settings


def extract_frontmatter(text: str) -> Tuple[dict, str]:
    """Extract YAML frontmatter from markdown text."""
    match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
    if match:
        try:
            metadata = yaml.safe_load(match.group(1)) or {}
            body = match.group(2)
            return metadata, body
        except yaml.YAMLError:
            pass
    return {}, text


def chunk_by_heading(text: str, max_chars: int = 800) -> list[str]:
    """
    Split markdown text by headings (## or ###).
    Sub-chunks sections that exceed max_chars.
    Skips empty chunks.
    """
    # Split by headings. Keep the heading by using a lookahead/lookbehind or regex split
    # A simple approach: split on newlines before ##
    parts = re.split(r"(?=\n## |\n### |^## |^### )", text)
    
    chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
            
        # Skip an empty heading like "## "
        if re.match(r"^(#{2,3})\s*$", part):
            continue
            
        if len(part) <= max_chars:
            chunks.append(part)
        else:
            # Sub-chunk by sentences/newlines
            sentences = re.split(r"(?<=[.!?])\s+|\n+", part)
            current_chunk = ""
            for sentence in sentences:
                if not sentence.strip():
                    continue
                if len(current_chunk) + len(sentence) + 1 <= max_chars:
                    current_chunk += (sentence + " ") if current_chunk else sentence
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = sentence
            if current_chunk:
                chunks.append(current_chunk.strip())

    return chunks


def make_chunk_id(filepath: str, index: int) -> str:
    """Generate a deterministic sha256 ID for a chunk."""
    hash_input = f"{filepath}::{index}".encode("utf-8")
    hash_hex = hashlib.sha256(hash_input).hexdigest()[:16]
    return f"chunk_{hash_hex}"


async def _call_embed_api(client: genai.Client, texts: list[str], task_type: str) -> list[list[float]]:
    """Raw call to Google API, separated for easier mocking."""
    # Run the sync genai client in a thread
    def _embed():
        result = client.models.embed_content(
            model="text-embedding-004",
            contents=texts,
            config=genai.types.EmbedContentConfig(task_type=task_type)
        )
        # return list of lists
        return [item.values for item in result.embeddings]
    
    return await asyncio.to_thread(_embed)


async def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    """Embed texts with text-embedding-004, handles rate limiting."""
    if not texts:
        return []
        
    client = genai.Client(api_key=settings.google_api_key)
    
    try:
        return await _call_embed_api(client, texts, task_type)
    except ResourceExhausted:
        print("Rate limit hit, sleeping 2s before retry...")
        await asyncio.sleep(2)
        return await _call_embed_api(client, texts, task_type)


async def run_ingest(docs_path: Path):
    if not docs_path.exists() or not docs_path.is_dir():
        print(f"Error: Directory '{docs_path}' does not exist.")
        return

    # Setup Chroma
    chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = chroma_client.get_or_create_collection(
        name="helix_docs",
        metadata={"hnsw:space": "cosine"},
    )

    all_ids = []
    all_texts = []
    all_metadatas = []

    # 1. Walk directory
    for root, _, files in os.walk(docs_path):
        for file in files:
            if file.endswith(".md"):
                filepath = Path(root) / file
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

                # 2. Extract and chunk
                metadata, body = extract_frontmatter(content)
                metadata["source"] = str(filepath.relative_to(docs_path))
                
                chunks = chunk_by_heading(body)
                
                for i, chunk_text in enumerate(chunks):
                    chunk_id = make_chunk_id(str(filepath), i)
                    all_ids.append(chunk_id)
                    all_texts.append(chunk_text)
                    all_metadatas.append(metadata.copy())

    if not all_texts:
        print("No markdown files or chunks found.")
        return

    # 3. Batch embed (batch size 20 to avoid limits)
    all_embeddings = []
    batch_size = 20
    for i in range(0, len(all_texts), batch_size):
        batch_texts = all_texts[i:i + batch_size]
        print(f"Embedding batch {i//batch_size + 1}/{(len(all_texts)-1)//batch_size + 1}...")
        embeddings = await embed_texts(batch_texts, "retrieval_document")
        all_embeddings.extend(embeddings)

    # 4. Upsert to Chroma
    # Chroma PersistentClient is sync
    def _upsert():
        collection.upsert(
            ids=all_ids,
            embeddings=all_embeddings,
            documents=all_texts,
            metadatas=all_metadatas,
        )
    
    await asyncio.to_thread(_upsert)
    print(f"Successfully ingested {len(all_ids)} chunks from {docs_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Markdown docs to ChromaDB")
    parser.add_argument("--path", type=str, required=True, help="Path to docs directory")
    args = parser.parse_args()
    
    asyncio.run(run_ingest(Path(args.path)))
