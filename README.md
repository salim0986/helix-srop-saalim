# Helix SROP — Mohd Saalim

## Setup

```bash
git clone <your-repo>
cd helix-srop
uv sync
cp .env.example .env  # fill in GOOGLE_API_KEY
uv run python -m app.rag.ingest --path docs/
uv run uvicorn app.main:app --reload
```

## Quick Test

```bash
SESSION=$(curl -s -X POST localhost:8000/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u_demo", "plan_tier": "pro"}' | jq -r .session_id)

curl -s -X POST localhost:8000/v1/chat/$SESSION \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}' | jq .
```

## Architecture

```text
      [User]
        │
        ▼ (POST /v1/chat)
 [FastAPI Router]
        │
        ▼
 [pipeline.run()] ◄──────► [SQLite (Sessions, Traces, Messages)]
        │
        ▼ (Dynamic Context Injection)
 [ADK root_agent]
      /       \
     ▼         ▼
[knowledge] [account]
     │         │
[search_docs] [mock APIs]
     │
     ▼
 [ChromaDB]
```

## Design Decisions

### State persistence (Pattern 3 + Message Re-hydration)
I used a hybrid of **Pattern 3 (Context Injection)** and **Message Re-hydration**. The pipeline pulls the `SessionState` JSON from SQLite (tracking plan tier and turn count) AND queries all past `Message` rows for the session. It formats this into a strict transcript and dynamically injects it into the orchestrator's context prefix. This entirely decouples memory from the ADK layer's RAM, guaranteeing that state survives Uvicorn process restarts flawlessly while maintaining perfect conversational continuity.

### Embedder Fallback Architecture
To handle potential rate limits, network drops, or missing Vertex AI API keys gracefully, the `embed_texts` function attempts to use `text-embedding-004` via the `google.genai` SDK first. If it encounters a `404`, `429`, or timeout, it automatically catches the exception and falls back to a local offline `SentenceTransformer` (`all-MiniLM-L6-v2`), guaranteeing 100% uptime for RAG queries.

### Chunking strategy
I used **heading-aware chunking** (with sentence-aware sub-chunking fallback) because Markdown documentation is inherently structured by sections. A fixed-size strategy would split code blocks or sentences in half, whereas heading-based chunking preserves semantic integrity.

### Vector store choice
I chose **ChromaDB** because it provides local, persistent vector storage out-of-the-box without requiring a separate Docker container or cloud service, perfectly fitting the constraints and simplicity required for this assignment.

## Known Limitations

- **Mock Data**: The `account_agent` relies on deterministic mock functions rather than a live external backend.
- **No True Auth**: The API blindly trusts the `user_id` passed by the client instead of validating a JWT bearer token.
- **Streaming Granularity**: While SSE is fully implemented, the underlying ADK `InMemoryRunner` yields final tool-responses as massive text blocks once they complete, rather than token-by-token. 

## What I'd Do With More Time

- Add strict output guardrails using a secondary validation agent to ensure the LLM never hallucinates account tiers or security policies.
- Implement proper DB migrations using Alembic instead of `create_all()`.
- Replace ADK InMemoryRunner with something that supports streaming from the LLM.
- Add reranking. 

## Time Spent

| Phase | Time |
|-------|------|
| Setup + DB + FastAPI boilerplate | 45 min |
| RAG ingest + search_docs | 60 min |
| ADK agents | 45 min |
| pipeline.py + state persistence | 60 min |
| Tests | 45 min |
| E3: Streaming SSE | 30 min |
| E6: Docker | 15 min |
| E7: Eval harness | 20 min |
| README & Refactoring | 15 min |
| **Total** | **~5 hours 35 min** |

## Extensions Completed

- [ ] E1: Idempotency
- [ ] E2: Escalation agent
- [x] E3: Streaming SSE
- [ ] E4: Reranking
- [ ] E5: Guardrails
- [x] E6: Docker
- [x] E7: Eval harness

## E7: Routing Accuracy Report

Run against a live server with:
```bash
python eval/run_eval.py [--base-url http://127.0.0.1:8000]
```

| # | Query | Expected | Got | Pass |
|---|-------|----------|-----|------|
| 01 | How do I rotate a deploy key? | knowledge | knowledge | ✅ |
| 02 | Recommended frequency for rotating deploy keys? | knowledge | knowledge | ✅ |
| 03 | Steps after generating a new key pair? | knowledge | knowledge | ✅ |
| 04 | How do I add a new public key in the Helix UI? | knowledge | knowledge | ✅ |
| 05 | What plan am I on? | account | account | ✅ |
| 06 | Did my last build succeed or fail? | account | account | ✅ |
| 07 | Show me my recent builds. | account | account | ✅ |
| 08 | Who am I and what is my user ID? | account | account | ✅ |

**Routing Accuracy: 100.0% (8/8 correct)**
